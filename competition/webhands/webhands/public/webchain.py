"""WebChain v2 (webagentlab/webchain, CC BY 4.0) -> text-only web-agent steps.

Self-contained: download metadata, pick a stratified sample, fetch the per-step
AXTree JSON politely, convert it to BrowserGym-style AXTree text, prune it with a
label-agnostic policy, locate the action target and map the action to the
BrowserGym high-level action space.

Facts this module relies on (verified on a 40-trajectory sample, see
data/public/WEBCHAIN.md):
  * metadata/actions.parquet has one row per raw step: action_type, selector,
    dom_path, rect (viewport px), value/input_text, href, host, ax_tree_url,
    html_dom_url and raw_step_json (which holds the rationale in `cot_sim`).
  * The AXTree JSON is a DOM-shaped tree: {role, name, attributes{...,
    data-imean-axt-id, html_tag}, client*/scroll*/offset* geometry, children}.
    Its `role` is a coarse tag mapping (a radio <input> is 'textbox', a
    <div role=option> is 'generic'), so roles are recomputed here.
  * The AXTree is the page state *before* the step's action. It has no <option>
    children for <select>, no shadow-DOM/iframe content, and only offset geometry
    (no absolute boxes); early (Sept 2024) captures have no geometry at all.

Pipeline per step: build_tree -> resolve_target (selector / dom_path / size+text)
-> serialize_budget (pruning depends only on the page) -> choose_label (pick the
printed element the action names) -> map_action.

CLI (run from the repo root):
  python -m webhands.public.webchain metadata                      # metadata parquet (~540 MB)
  python -m webhands.public.webchain sample --n 1500 --cap 25 --out PLAN.json
  python -m webhands.public.webchain fetch PLAN.json               # AXTrees, <=2 req/s, gzip cache
  python -m webhands.public.webchain convert PLAN.json             # per-step diagnostics + stats
  python -m webhands.public.webchain examples PLAN.json --out X.jsonl  # text-only SFT steps
"""

from __future__ import annotations

import argparse
import gzip
import json
import math
import random
import re
import statistics
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable

REPO_ID = "webagentlab/webchain"
sys.setrecursionlimit(max(sys.getrecursionlimit(), 20000))
ROOT = Path(__file__).resolve().parents[2]
RAW_DIR = ROOT / "data" / "public" / "raw" / "webchain"
HF_DIR = RAW_DIR / "hf"
AXT_DIR = RAW_DIR / "axt"
META_DIR = HF_DIR / "data" / "seed_sft" / "metadata"
USER_AGENT = "Mozilla/5.0 (compatible; dataset-research-fetcher/0.1)"

ACTION_COLUMNS = [
    "trace_uid", "source_step_index", "source_step_id", "action_type", "included_in_sft",
    "exclude_reason", "selector", "dom_path", "rect", "value", "input_text", "title",
    "href", "host", "host_title", "ax_tree_url", "html_dom_url", "scroll_x", "scroll_y",
    "viewport", "bbox_normalized", "attributes", "cot_source", "cot_model",
]

# --------------------------------------------------------------------------------------
# metadata
# --------------------------------------------------------------------------------------


def download_metadata(include_actions: bool = True) -> Path:
    """Download the consolidated metadata tables (no screenshots). ~540 MB with actions."""
    from huggingface_hub import hf_hub_download

    files = ["data/seed_sft/metadata/traces.parquet", "data/seed_sft/metadata/windows.parquet",
             "data/seed_sft/metadata/action_mapping.tsv", "data/seed_sft/metadata/intent_taxonomy.tsv",
             "README.md", "LICENSE", "data/seed_sft/README.md", "data/trace_sft/README.md"]
    if include_actions:
        files.append("data/seed_sft/metadata/actions.parquet")
    for f in files:
        hf_hub_download(REPO_ID, f, repo_type="dataset", local_dir=str(HF_DIR))
    return META_DIR


def load_traces():
    import pandas as pd

    t = pd.read_parquet(META_DIR / "traces.parquet")
    t["host_norm"] = t["primary_host"].fillna("").str.lower().str.replace(r"^www\d?\.", "", regex=True)
    return t


def load_actions(columns: list[str] | None = None, trace_uids: Iterable[str] | None = None):
    import pyarrow.compute as pc
    import pyarrow.parquet as pq

    cols = list(columns or ACTION_COLUMNS)
    for k in ("trace_uid", "source_step_index"):
        if k not in cols:
            cols.append(k)
    tbl = pq.read_table(META_DIR / "actions.parquet", columns=cols)
    if trace_uids is not None:
        tbl = tbl.filter(pc.is_in(tbl["trace_uid"], value_set=__import__("pyarrow").array(list(trace_uids))))
    df = tbl.to_pandas()
    return df.sort_values(["trace_uid", "source_step_index"]).reset_index(drop=True)


_CJK = re.compile(r"[぀-ヿ㐀-鿿가-힯＀-￯]")


def is_english_text(s: str | None) -> bool:
    s = s or ""
    if _CJK.search(s):
        return False
    letters = re.findall(r"[^\W\d_]", s)
    if not letters:
        return False
    ascii_letters = sum(1 for ch in letters if ch.isascii())
    return ascii_letters / len(letters) >= 0.95


def add_language_columns(traces, actions_light):
    """English task = English query AND no CJK page title on any step (proxy for page language)."""
    cjk = actions_light["host_title"].fillna("").str.contains(_CJK.pattern, regex=True)
    page_cjk = cjk.groupby(actions_light["trace_uid"]).mean()
    traces = traces.copy()
    traces["query_en"] = traces["query"].map(is_english_text)
    traces["page_cjk_share"] = traces["uid"].map(page_cjk).fillna(0.0)
    traces["english_task"] = traces["query_en"] & (traces["page_cjk_share"] == 0) & ~traces[
        "first_href"].fillna("").str.contains(r"/(?:zh|cn|zh-cn|zh-hk|ja|ko)(?:/|$)|[?&](?:lang|locale)=zh", regex=True)
    return traces


# --------------------------------------------------------------------------------------
# sampling
# --------------------------------------------------------------------------------------


def stratified_sample(traces, n: int, per_host_cap: int = 25, seed: int = 0, english_only: bool = True,
                      min_axt_steps: int = 2, axt_counts=None):
    """Round-robin over hosts (random host order, random traces within host) until n traces.

    With n <= number of hosts this yields one trace per host; with larger n it fills hosts
    evenly up to `per_host_cap`.
    """
    rng = random.Random(seed)
    df = traces
    if english_only:
        df = df[df["english_task"]]
    if axt_counts is not None:
        df = df[df["uid"].map(axt_counts).fillna(0) >= min_axt_steps]
    by_host: dict[str, list[str]] = {}
    for uid, host in zip(df["uid"], df["host_norm"]):
        by_host.setdefault(host, []).append(uid)
    hosts = sorted(by_host)
    rng.shuffle(hosts)
    for h in hosts:
        rng.shuffle(by_host[h])
    picked: list[str] = []
    rnd = 0
    while len(picked) < n and rnd < per_host_cap:
        progressed = False
        for h in hosts:
            if rnd < len(by_host[h]) and len(picked) < n:
                picked.append(by_host[h][rnd])
                progressed = True
        if not progressed:
            break
        rnd += 1
    return picked


def make_plan(n: int = 40, seed: int = 0, per_host_cap: int = 25, out: Path | None = None) -> dict:
    traces = load_traces()
    light = load_actions(["trace_uid", "host_title", "ax_tree_url"])
    traces = add_language_columns(traces, light)
    axt_counts = (light["ax_tree_url"].fillna("") != "").groupby(light["trace_uid"]).sum()
    uids = stratified_sample(traces, n, per_host_cap=per_host_cap, seed=seed, axt_counts=axt_counts)
    sel = light[light["trace_uid"].isin(set(uids)) & (light["ax_tree_url"].fillna("") != "")]
    plan = {"seed": seed, "n": n, "per_host_cap": per_host_cap, "trace_uids": uids,
            "urls": sorted(set(sel["ax_tree_url"]))}
    if out:
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(plan, indent=1), encoding="utf-8")
    return plan


# --------------------------------------------------------------------------------------
# polite fetching
# --------------------------------------------------------------------------------------


class RateLimiter:
    def __init__(self, rate_per_s: float):
        self.interval = 1.0 / rate_per_s
        self.lock = threading.Lock()
        self.next_t = 0.0

    def wait(self) -> None:
        with self.lock:
            now = time.monotonic()
            t = max(now, self.next_t)
            self.next_t = t + self.interval
        if t > now:
            time.sleep(t - now)


def axt_cache_path(url: str, cache_dir: Path = AXT_DIR) -> Path:
    name = url.rstrip("/").rsplit("/", 1)[-1]
    name = re.sub(r"[^A-Za-z0-9._-]", "_", name)
    return cache_dir / (name + ".gz")


def fetch_axtrees(urls: list[str], cache_dir: Path = AXT_DIR, rate_per_s: float = 2.0, workers: int = 4,
                  retries: int = 3, timeout: float = 60.0, log_every: int = 25) -> dict:
    """Fetch AXTree JSON files into a gzip cache. At most `rate_per_s` request starts per second."""
    import requests

    cache_dir.mkdir(parents=True, exist_ok=True)
    todo = [u for u in urls if u and not axt_cache_path(u, cache_dir).exists()]
    limiter = RateLimiter(rate_per_s)
    local = threading.local()
    stats = {"requested": len(urls), "cached_before": len(urls) - len(todo), "ok": 0, "failed": 0,
             "bytes": 0, "errors": {}}
    lock = threading.Lock()
    t0 = time.time()

    def session():
        if not hasattr(local, "s"):
            local.s = requests.Session()
            local.s.headers["User-Agent"] = USER_AGENT
        return local.s

    def one(url: str) -> None:
        err = ""
        for attempt in range(retries):
            limiter.wait()
            try:
                r = session().get(url, timeout=timeout)
                if r.status_code == 200:
                    body = r.content
                    json.loads(body)  # validate
                    p = axt_cache_path(url, cache_dir)
                    tmp = p.with_suffix(".tmp")
                    tmp.write_bytes(gzip.compress(body, compresslevel=6))
                    tmp.replace(p)
                    with lock:
                        stats["ok"] += 1
                        stats["bytes"] += len(body)
                    return
                err = f"http_{r.status_code}"
                if r.status_code in (403, 404, 410):
                    break
            except Exception as exc:  # network or JSON error
                err = type(exc).__name__
            time.sleep(2 ** attempt)
        with lock:
            stats["failed"] += 1
            stats["errors"][err] = stats["errors"].get(err, 0) + 1
            (cache_dir / "_failed.txt").open("a", encoding="utf-8").write(f"{url}\t{err}\n")

    done = 0
    with ThreadPoolExecutor(max_workers=workers) as ex:
        for _ in ex.map(one, todo):
            done += 1
            if log_every and done % log_every == 0:
                el = time.time() - t0
                print(f"  fetched {done}/{len(todo)}  {stats['bytes']/1e6:.0f} MB  {el:.0f}s", flush=True)
    stats["seconds"] = round(time.time() - t0, 1)
    return stats


def load_axt(url: str, cache_dir: Path = AXT_DIR) -> dict | None:
    p = axt_cache_path(url, cache_dir)
    if not p.exists():
        return None
    return json.loads(gzip.decompress(p.read_bytes()))


# --------------------------------------------------------------------------------------
# tree model
# --------------------------------------------------------------------------------------

INTERACTIVE_ROLES = {
    "link", "button", "textbox", "searchbox", "combobox", "listbox", "option", "checkbox", "radio",
    "switch", "slider", "spinbutton", "menuitem", "menuitemcheckbox", "menuitemradio", "tab",
    "treeitem", "gridcell", "columnheader", "rowheader",
}
LANDMARK_ROLES = {"main", "navigation", "banner", "contentinfo", "form", "dialog", "alertdialog",
                  "search", "complementary", "region", "menu", "menubar", "tablist", "listbox", "tree",
                  "grid", "table", "radiogroup", "group", "toolbar", "alert", "heading", "list", "row"}
ARIA_ROLES = INTERACTIVE_ROLES | LANDMARK_ROLES | {
    "img", "listitem", "paragraph", "article", "cell", "figure", "status", "tooltip", "tabpanel",
    "presentation", "none", "generic", "separator", "progressbar", "scrollbar", "log", "marquee",
    "timer", "note", "term", "definition", "feed", "math", "document", "application", "rowgroup",
}
SKIP_TAGS = {"head", "script", "style", "noscript", "template", "meta", "link", "base", "title"}
SVG_INNER = {"path", "defs", "use", "symbol", "g", "circle", "rect", "line", "polyline", "polygon", "ellipse",
             "clippath", "lineargradient", "radialgradient", "stop", "mask", "pattern", "text", "tspan"}
TAG_ROLE = {
    "button": "button", "select": "combobox", "textarea": "textbox", "option": "option",
    "h1": "heading", "h2": "heading", "h3": "heading", "h4": "heading", "h5": "heading", "h6": "heading",
    "ul": "list", "ol": "list", "li": "listitem", "nav": "navigation", "main": "main",
    "header": "banner", "footer": "contentinfo", "form": "form", "table": "table", "tr": "row",
    "td": "cell", "th": "columnheader", "img": "img", "dialog": "dialog", "p": "paragraph",
    "label": "LabelText", "summary": "button", "details": "group", "fieldset": "group",
    "aside": "complementary", "article": "article", "figure": "figure", "iframe": "iframe",
    "progress": "progressbar", "hr": "separator", "dl": "list", "dt": "term", "dd": "definition",
    "section": "region", "menu": "list", "video": "video", "audio": "audio", "canvas": "canvas",
    "svg": "img",
}
INPUT_ROLE = {
    "checkbox": "checkbox", "radio": "radio", "submit": "button", "button": "button", "reset": "button",
    "image": "button", "range": "slider", "number": "spinbutton", "search": "searchbox",
    "file": "button", "color": "button",
}
# class-name hints that a non-semantic element is clickable (label-agnostic page features)
CLICKY_CLASS = re.compile(
    r"(?:^|[\s_-])(?:btn|button|clickable|cta|option|opt|item|link|tab|card|tile|menu|dropdown|select|"
    r"toggle|checkbox|radio|swatch|chip|pill|filter|facet|day|date|calendar|suggest|autocomplete|"
    r"result|choice|close|nav|pagination|page|arrow|next|prev|thumbnail|thumb|product|accordion|"
    r"trigger|picker|counter|plus|minus|increment|decrement|switch|star|rating|sort|tag|size|color)"
    r"(?:$|[\s_A-Z0-9-])", re.I)


CUSTOM_INTERACTIVE = re.compile(r"(?:link|button|btn|checkbox|radio|select|input|combobox|toggle|switch|"
                                r"menuitem|tab)(?:$|-)")
_ICON_LIGATURE = re.compile(
    r"(?:keyboard_arrow_(?:down|up|left|right)|arrow_(?:forward|back|drop_down|drop_up|right_alt|left_alt)(?:_ios)?|"
    r"expand_(?:more|less)|chevron_(?:right|left)|navigate_(?:next|before)|attach_money|near_me|location_on|"
    r"check_box(?:_outline_blank)?|radio_button_(?:checked|unchecked)|favorite_border|more_(?:vert|horiz)|"
    r"shopping_(?:cart|bag)|account_circle|open_in_new|info_outline|calendar_today|flight_(?:takeoff|land)|"
    r"swap_(?:horiz|vert)|add_circle(?:_outline)?|remove_circle(?:_outline)?|star_(?:border|half|rate))")


def _ws(s: str) -> str:
    s = re.sub(r"\s+", " ", s or "").strip()
    if "_" in s:
        s = _ICON_LIGATURE.sub(" ", s)
        s = re.sub(r"\s+", " ", s).strip()
    return s


@dataclass
class Node:
    bid: str
    tag: str
    raw_role: str
    attrs: dict
    text: str            # JSON `name` (own text for leaves)
    w: float
    h: float
    children: list["Node"] = field(default_factory=list)
    parent: "Node | None" = None
    depth: int = 0
    index_in_parent: int = 0   # 1-based among element siblings (for :nth-child)
    role: str = ""
    name: str = ""
    props: list[str] = field(default_factory=list)
    visible: bool = True
    interactive: bool = False
    clicky: bool = False


def compute_role(tag: str, attrs: dict, raw_role: str) -> str:
    r = (attrs.get("role") or "").strip().split(" ")[0].lower()
    if r in ARIA_ROLES:
        return "generic" if r in ("presentation", "none") else r
    if tag == "a":
        return "link" if attrs.get("href") is not None else "generic"
    if tag == "input":
        t = (attrs.get("type") or "text").lower()
        if t == "hidden":
            return "hidden"
        if t in INPUT_ROLE:
            return INPUT_ROLE[t]
        return "combobox" if attrs.get("list") else "textbox"
    if tag == "select":
        return "listbox" if attrs.get("multiple") is not None else "combobox"
    if tag in TAG_ROLE:
        return TAG_ROLE[tag]
    if attrs.get("contenteditable") in ("", "true"):
        return "textbox"
    if raw_role and raw_role not in ("generic", "textbox", "document"):
        return raw_role
    return "generic"


def _truthy_aria(attrs: dict, key: str) -> str | None:
    v = attrs.get(key)
    if v is None:
        return None
    return str(v).lower()


def compute_props(node: Node) -> list[str]:
    a, role, tag = node.attrs, node.role, node.tag
    props: list[str] = []
    if role in ("textbox", "searchbox", "combobox", "spinbutton", "slider") or tag in ("input", "textarea", "select"):
        val = a.get("value")
        if val not in (None, "") and role not in ("button",):
            props.append(f"value={_q(_ws(str(val))[:80])}")
        if a.get("placeholder"):
            props.append(f"placeholder={_q(_ws(a['placeholder'])[:60])}")
    if role in ("checkbox", "radio", "switch", "menuitemcheckbox", "menuitemradio"):
        ac = _truthy_aria(a, "aria-checked")
        if a.get("checked") is not None or ac == "true":
            props.append("checked")
        elif ac == "mixed":
            props.append("checked='mixed'")
    if a.get("selected") is not None or _truthy_aria(a, "aria-selected") == "true":
        props.append("selected")
    if _truthy_aria(a, "aria-current") not in (None, "false"):
        props.append("current")
    ae = _truthy_aria(a, "aria-expanded")
    if ae in ("true", "false"):
        props.append("expanded=True" if ae == "true" else "expanded=False")
    if _truthy_aria(a, "aria-pressed") == "true":
        props.append("pressed")
    if a.get("required") is not None or _truthy_aria(a, "aria-required") == "true":
        props.append("required")
    if a.get("disabled") is not None or _truthy_aria(a, "aria-disabled") == "true":
        props.append("disabled")
    if a.get("readonly") is not None:
        props.append("readonly")
    if a.get("autofocus") is not None:
        props.append("focused")
    if role == "link" and a.get("href"):
        href = a["href"]
        if not href.startswith(("javascript:", "#", "mailto:", "tel:")):
            node._url = href  # type: ignore[attr-defined]
    if role == "heading":
        m = re.match(r"h([1-6])$", tag)
        if m:
            props.append(f"level={m.group(1)}")
    return props


def _q(s: str) -> str:
    return "'" + s.replace("\\", "\\\\").replace("'", "\\'") + "'"


def build_tree(js: dict) -> tuple[Node, dict[str, Node], str]:
    """Build the Node tree from AXTree JSON. Returns (root, bid->node, page_title)."""
    by_bid: dict[str, Node] = {}
    title = ""

    def rec(x: dict, parent: Node | None, depth: int, idx: int) -> Node:
        nonlocal title
        a = x.get("attributes") or {}
        tag = (a.get("html_tag") or "").lower()
        bid = str(a.get("data-imean-axt-id", ""))
        attrs = {k: v for k, v in a.items() if k not in ("data-imean-axt-id", "html_tag")}
        n = Node(bid=bid, tag=tag, raw_role=x.get("role") or "", attrs=attrs, text=x.get("name") or "",
                 w=float(x.get("offsetWidth") or 0), h=float(x.get("offsetHeight") or 0),
                 parent=parent, depth=depth, index_in_parent=idx)
        if tag == "title" and not title:
            title = _ws(n.text)
        if bid:
            by_bid[bid] = n
        k = 0
        for c in x.get("children") or []:
            if not isinstance(c, dict):
                continue
            k += 1
            n.children.append(rec(c, n, depth + 1, k))
        return n

    root = rec(js, None, 0, 1)
    _annotate(root)
    return root, by_bid, title


def _own_hidden(n: Node) -> bool:
    a = n.attrs
    style = (a.get("style") or "").replace(" ", "").lower()
    return (n.tag in SKIP_TAGS or a.get("hidden") is not None or a.get("aria-hidden") == "true"
            or "display:none" in style or "visibility:hidden" in style or n.role == "hidden")


def _annotate(root: Node) -> None:
    """Roles, visibility, interactivity, names, properties.

    Visibility: an element is rendered if it is not explicitly hidden (hidden attr,
    aria-hidden, inline display:none / visibility:hidden, <input type=hidden>, <head>) and it
    has a non-zero offset box, or it is a zero-size wrapper (e.g. display:contents) with a
    rendered descendant. <svg> has no offset box, so it inherits its parent's box; <option>
    is kept (closed <select>), as are 1px sr-only radio/checkbox inputs.
    """
    def down(n: Node, hidden: bool, in_svg: bool) -> None:
        n.role = compute_role(n.tag, n.attrs, n.raw_role)
        n._hidden = hidden or _own_hidden(n) or (in_svg and n.tag in SVG_INNER)  # type: ignore[attr-defined]
        a = n.attrs
        n.interactive = (not in_svg) and (
            n.role in INTERACTIVE_ROLES or n.tag in ("input", "select", "textarea", "button")
            or (n.tag == "a" and a.get("href") is not None) or a.get("onclick") is not None
            or (a.get("tabindex") not in (None, "-1") and n.tag not in ("html", "body"))
            # web components whose inner <a>/<button> lives in an uncaptured shadow root
            or ("-" in n.tag and bool(CUSTOM_INTERACTIVE.search(n.tag))))
        n.clicky = n.interactive or bool(CLICKY_CLASS.search(a.get("class") or "")) or n.role == "LabelText"
        for c in n.children:
            down(c, n._hidden, in_svg or n.tag == "svg")  # type: ignore[attr-defined]

    # early captures (Sept 2024) carry no geometry at all: then visibility = not hidden
    no_geom = root.w == 0 and root.h == 0 and not any(m.w or m.h for m in iter_nodes(root))

    def up(n: Node) -> bool:
        kids = [up(c) for c in n.children]
        if n._hidden:  # type: ignore[attr-defined]
            n.visible = False
            return False
        if no_geom or n.tag in ("html", "body", "option"):
            n.visible = True
        elif n.tag == "svg":
            p = n.parent
            n.visible = p is not None and (p.w > 0 or p.h > 0)
        elif n.tag == "input" and (n.attrs.get("type") or "").lower() in ("radio", "checkbox"):
            n.visible = True
        else:
            n.visible = n.w > 0 or n.h > 0 or any(kids)
        return n.visible

    down(root, False, False)
    up(root)
    labels: dict[str, str] = {}
    for n in iter_nodes(root):
        if n.tag == "label" and n.attrs.get("for"):
            t = _ws(n.text) or _content_text(n, 150)
            if t:
                labels.setdefault(n.attrs["for"], t)
    for n in iter_nodes(root):
        n.name = _accessible_name(n, labels)
        n.props = compute_props(n)


NAME_FROM_CONTENT = {"link", "button", "option", "menuitem", "menuitemcheckbox", "menuitemradio", "tab",
                     "checkbox", "radio", "switch", "treeitem", "cell", "gridcell", "columnheader",
                     "rowheader", "heading", "LabelText", "tooltip", "term"}
FORM_FIELDS = {"textbox", "searchbox", "combobox", "listbox", "spinbutton", "slider", "checkbox", "radio",
               "switch"}


def _content_text(n: Node, limit: int = 300) -> str:
    """Text of a subtree: take a node's own JSON name when present (it already covers its
    leaf text), otherwise descend. Skips hidden subtrees."""
    out: list[str] = []
    total = [0]

    def rec(m: Node) -> None:
        if total[0] > limit or _hidden_flag(m):
            return
        if m.tag == "img":
            alt = _ws(m.attrs.get("alt") or "")
            if alt:
                out.append(alt)
                total[0] += len(alt)
            return
        t = _ws(m.attrs.get("aria-label") or "") or _ws(m.text)
        if t:
            out.append(t)
            total[0] += len(t)
            return
        for c in m.children:
            rec(c)

    for c in n.children:
        rec(c)
    return _ws(" ".join(out))


def _accessible_name(n: Node, labels: dict[str, str] | None = None) -> str:
    a = n.attrs
    if a.get("aria-label"):
        return _ws(a["aria-label"])
    if n.tag == "img":
        return _ws(a.get("alt") or a.get("title") or "")
    if n.tag == "svg":
        for c in n.children:
            if c.tag == "title" and _ws(c.text):
                return _ws(c.text)
        return _ws(a.get("title") or "")
    if n.tag == "input" and (a.get("type") or "").lower() in ("submit", "button", "reset"):
        return _ws(a.get("value") or n.text)
    if n.role in FORM_FIELDS and n.tag in ("input", "select", "textarea"):
        if labels and a.get("id") and a["id"] in labels:
            return labels[a["id"]]
        p, k = n.parent, 0
        while p is not None and k < 3:
            if p.tag == "label":
                return _ws(p.text) or _content_text(p, 150)
            p, k = p.parent, k + 1
        return _ws(a.get("title") or a.get("aria-placeholder") or "")
    txt = _ws(n.text)
    if n.role in NAME_FROM_CONTENT:
        return txt or _content_text(n) or _ws(a.get("title") or "")
    if txt:
        return txt
    if n.role in INTERACTIVE_ROLES:
        return _ws(a.get("title") or a.get("alt") or "")
    return ""


def iter_nodes(n: Node):
    yield n
    for c in n.children:
        yield from iter_nodes(c)


# --------------------------------------------------------------------------------------
# CSS selector matching (subset: tag, #id, .class, [attr], [attr=v], :nth-child(n), :not(...),
# child '>' and descendant ' ' combinators, backslash escapes)
# --------------------------------------------------------------------------------------


@dataclass
class Compound:
    tag: str | None = None
    ids: list[str] = field(default_factory=list)
    classes: list[str] = field(default_factory=list)
    attrs: list[tuple[str, str | None, str | None]] = field(default_factory=list)  # (name, op, value)
    nth: int | None = None
    nots: list["Compound"] = field(default_factory=list)
    unsupported: bool = False


def _read_ident(s: str, i: int) -> tuple[str, int]:
    out = []
    while i < len(s):
        ch = s[i]
        if ch == "\\" and i + 1 < len(s):
            # css escape: hex or literal
            m = re.match(r"[0-9a-fA-F]{1,6} ?", s[i + 1:])
            if m:
                out.append(chr(int(m.group(0).strip(), 16)))
                i += 1 + len(m.group(0))
            else:
                out.append(s[i + 1])
                i += 2
            continue
        if re.match(r"[\w\-\u0080-￿]", ch):
            out.append(ch)
            i += 1
            continue
        break
    return "".join(out), i


def parse_selector(sel: str) -> list[tuple[str, Compound]]:
    """Returns [(combinator, compound), ...]; the first combinator is ''."""
    s = sel.strip()
    out: list[tuple[str, Compound]] = []
    i = 0
    comb = ""
    while i < len(s):
        if s[i].isspace() or s[i] == ">":
            j = i
            saw_gt = False
            while j < len(s) and (s[j].isspace() or s[j] == ">"):
                saw_gt |= s[j] == ">"
                j += 1
            comb = ">" if saw_gt else " "
            i = j
            continue
        c, i = _parse_compound(s, i)
        out.append((comb if out else "", c))
        comb = " "
    return out


def _parse_compound(s: str, i: int) -> tuple[Compound, int]:
    c = Compound()
    if i < len(s) and s[i] == "*":
        i += 1
    elif i < len(s) and re.match(r"[A-Za-z\\]", s[i]):
        c.tag, i = _read_ident(s, i)
        c.tag = c.tag.lower()
    while i < len(s) and not (s[i].isspace() or s[i] == ">"):
        ch = s[i]
        if ch == "#":
            v, i = _read_ident(s, i + 1)
            c.ids.append(v)
        elif ch == ".":
            v, i = _read_ident(s, i + 1)
            c.classes.append(v)
        elif ch == "[":
            j = i + 1
            depth_q = None
            while j < len(s) and (s[j] != "]" or depth_q):
                if s[j] in "\"'":
                    depth_q = None if depth_q == s[j] else (depth_q or s[j])
                j += 1
            body = s[i + 1:j]
            m = re.match(r"\s*([^\s~|^$*=\]]+)\s*(?:([~|^$*]?=)\s*(?:\"([^\"]*)\"|'([^']*)'|([^\s\]]+)))?\s*(?:[is])?\s*$", body)
            if m:
                val = m.group(3) if m.group(3) is not None else (m.group(4) if m.group(4) is not None else m.group(5))
                c.attrs.append((m.group(1).replace("\\", ""), m.group(2), val))
            else:
                c.unsupported = True
            i = j + 1
        elif ch == ":":
            m = re.match(r":nth-child\(\s*(\d+)\s*\)", s[i:])
            if m:
                c.nth = int(m.group(1))
                i += len(m.group(0))
                continue
            m = re.match(r":not\(", s[i:])
            if m:
                j = i + 5
                d = 1
                while j < len(s) and d:
                    d += {"(": 1, ")": -1}.get(s[j], 0)
                    j += 1
                inner = s[i + 5:j - 1]
                sub, _ = _parse_compound(inner, 0)
                c.nots.append(sub)
                i = j
                continue
            # other pseudo (e.g. :hover) - skip ident and optional (...)
            _, i = _read_ident(s, i + 1)
            if i < len(s) and s[i] == "(":
                d = 1
                i += 1
                while i < len(s) and d:
                    d += {"(": 1, ")": -1}.get(s[i], 0)
                    i += 1
            c.unsupported = True
        else:
            i += 1
    return c, i


def _match_compound(n: Node, c: Compound, use_nth: bool = True) -> bool:
    a = n.attrs
    if c.tag and n.tag != c.tag:
        return False
    if c.ids and a.get("id") not in c.ids:
        return False
    if c.classes:
        cls = set((a.get("class") or "").split())
        if not all(x in cls for x in c.classes):
            return False
    for name, op, val in c.attrs:
        v = a.get(name)
        if v is None:
            return False
        v = str(v)
        if op is None:
            continue
        if op == "=" and v != val:
            return False
        if op == "~=" and val not in v.split():
            return False
        if op == "^=" and not v.startswith(val or ""):
            return False
        if op == "$=" and not v.endswith(val or ""):
            return False
        if op == "*=" and (val or "") not in v:
            return False
        if op == "|=" and not (v == val or v.startswith((val or "") + "-")):
            return False
    if use_nth and c.nth is not None and n.index_in_parent != c.nth:
        return False
    for sub in c.nots:
        if _match_compound(n, sub, use_nth):
            return False
    return True


def select(root: Node, sel: str, use_nth: bool = True) -> list[Node]:
    parts = parse_selector(sel)
    if not parts:
        return []
    last_comb, last = parts[-1]
    res = []
    for n in iter_nodes(root):
        if _match_compound(n, last, use_nth) and _match_chain(n, parts, len(parts) - 1, use_nth):
            res.append(n)
    return res


def _match_chain(n: Node, parts, k: int, use_nth: bool) -> bool:
    if k == 0:
        return True
    comb = parts[k][0]
    prev = parts[k - 1][1]
    p = n.parent
    if comb == ">":
        return p is not None and _match_compound(p, prev, use_nth) and _match_chain(p, parts, k - 1, use_nth)
    while p is not None:
        if _match_compound(p, prev, use_nth) and _match_chain(p, parts, k - 1, use_nth):
            return True
        p = p.parent
    return False


def match_dom_path(root: Node, dom_path: str) -> list[Node]:
    """dom_path is 'body>div>...>span' (tags only)."""
    tags = [t.strip().lower() for t in (dom_path or "").split(">") if t.strip()]
    if not tags:
        return []
    res = []
    for n in iter_nodes(root):
        if n.tag != tags[-1]:
            continue
        p, ok = n, True
        for t in reversed(tags[:-1]):
            p = p.parent
            if p is None or p.tag != t:
                ok = False
                break
        if ok:
            res.append(n)
    return res


# --------------------------------------------------------------------------------------
# target resolution
# --------------------------------------------------------------------------------------


def _hidden_flag(n: Node) -> bool:
    return getattr(n, "_hidden") if hasattr(n, "_hidden") else _own_hidden(n)


def _rect(step: dict) -> tuple[float, float] | None:
    try:
        r = json.loads(step.get("rect") or "{}")
        return float(r["width"]), float(r["height"])
    except Exception:
        return None


def _size_ok(n: Node, wh: tuple[float, float] | None, tol: float = 3.0) -> bool:
    if wh is None:
        return False
    return abs(n.w - wh[0]) <= tol and abs(n.h - wh[1]) <= tol


def _norm_txt(s: str) -> str:
    return re.sub(r"\W+", "", (s or "").lower())


def _subtree_text(n: Node, limit: int = 400) -> str:
    out = []
    for m in iter_nodes(n):
        if m.text:
            out.append(m.text)
        if sum(map(len, out)) > limit:
            break
    return " ".join(out)


def _text_ok(n: Node, step: dict) -> bool | None:
    """None if the step has no usable text, else whether n's text contains it."""
    val = _norm_txt(step.get("value") or "")[:60]
    if not val or step.get("action_type") in ("type", "paste", "press_enter", "select"):
        return None
    return val in _norm_txt(_subtree_text(n)) or val in _norm_txt(n.name)


def _disambiguate(cands: list[Node], step: dict) -> list[Node]:
    if len(cands) <= 1:
        return cands
    wh = _rect(step)
    sized = [c for c in cands if _size_ok(c, wh)]
    if sized:
        cands = sized
    if len(cands) > 1:
        t = [c for c in cands if _text_ok(c, step)]
        if t:
            cands = t
    if len(cands) > 1:
        vis = [c for c in cands if c.visible]
        if vis:
            cands = vis
    return cands


def _strong(n: Node, step: dict) -> bool:
    """Independent evidence that n is the recorded element: same box size, and same text
    when the step has text."""
    t = _text_ok(n, step)
    return _size_ok(n, _rect(step)) and t is not False


def _select_parts(root: Node, parts, use_nth: bool) -> list[Node]:
    if not parts:
        return []
    parts = [("", parts[0][1])] + list(parts[1:])
    last = parts[-1][1]
    return [n for n in iter_nodes(root)
            if _match_compound(n, last, use_nth) and _match_chain(n, parts, len(parts) - 1, use_nth)]


def resolve_target(root: Node, step: dict) -> tuple[Node | None, str]:
    """Find the node the step's action refers to. Returns (node, method).

    Order: full CSS selector -> selector ignoring :nth-child -> shortest selector suffix
    confirmed by box size/text -> recorded tag path (dom_path) confirmed by size/text ->
    text+size anywhere -> (typing/select actions) the only entry field of that size.
    """
    sel = (step.get("selector") or "").strip()
    parts = []
    if sel:
        try:
            parts = parse_selector(sel)
        except Exception:
            parts = []
    # <option> elements are not in the AXTree JSON: target the <select>
    if parts and parts[-1][1].tag == "option":
        parts = parts[:-1]
    if parts:
        c = _select_parts(root, parts, True)
        if len(c) == 1:
            return c[0], "selector"
        if len(c) > 1:
            d = _disambiguate(c, step)
            return d[0], ("selector+disambig" if len(d) == 1 else "selector_ambiguous")
        c = _select_parts(root, parts, False)
        d = _disambiguate(c, step)
        if len(d) == 1 or (d and len(c) <= 3):
            return d[0], "selector_relaxed"
        for i in range(1, len(parts)):
            c = _select_parts(root, parts[i:], True) or _select_parts(root, parts[i:], False)
            if not c:
                continue
            strong = [n for n in c if _strong(n, step)]
            if len(strong) == 1:
                return strong[0], "selector_suffix"
            if len(c) == 1 and _text_ok(c[0], step):
                return c[0], "selector_suffix"
    wh = _rect(step)
    c = match_dom_path(root, step.get("dom_path") or "")
    strong = [n for n in c if _strong(n, step)]
    if len(strong) == 1:
        return strong[0], "dom_path+size"
    tags = [t for t in (step.get("dom_path") or "").split(">") if t.strip()]
    if len(tags) >= 3:
        c = match_dom_path(root, ">".join(tags[-3:]))
        strong = [n for n in c if _strong(n, step) and _text_ok(n, step) is not None]
        if len(strong) == 1:
            return strong[0], "dom_path_suffix+size+text"
    val = _norm_txt(step.get("value") or "")
    if val and wh and step.get("action_type") not in ("type", "paste", "press_enter"):
        c = [n for n in iter_nodes(root) if _size_ok(n, wh) and _norm_txt(n.name or n.text)[:200] == val[:200]]
        if len(c) == 1:
            return c[0], "text+size"
    if len(val) >= 3 and step.get("action_type") in ("click", "hover", "double_click"):
        c = [n for n in iter_nodes(root) if n.visible and _norm_txt(n.name)[:200] == val[:200]]
        if len(c) == 1:
            return c[0], "text_unique"
    if step.get("action_type") in ("type", "paste", "press_enter", "select") and wh:
        want = "select" if step.get("action_type") == "select" else None
        c = [n for n in iter_nodes(root) if n.visible and _size_ok(n, wh, 2.0) and (
            n.tag == want if want else n.role in ("textbox", "searchbox", "combobox"))]
        if len(c) == 1:
            return c[0], "input+size"
    return None, "unmatched"


def lift_target(n: Node, max_up: int = 6) -> Node:
    """If the raw target is a non-interactive descendant (e.g. a <span> inside a button or
    option), return the nearest interactive ancestor; otherwise the node itself."""
    if n.interactive:
        return n
    p, k = n.parent, 0
    while p is not None and k < max_up:
        if p.interactive and p.tag not in ("body", "html", "form"):
            return p
        p, k = p.parent, k + 1
    return n


TEXT_ENTRY = {"textbox", "searchbox", "combobox", "spinbutton"}


def _viewport_area(step: dict) -> float:
    try:
        v = json.loads(step.get("viewport") or "{}")
        return float(v["width"]) * float(v["height"])
    except Exception:
        return 1280.0 * 720.0


def is_background_click(raw: Node, step: dict) -> bool:
    """A click on a big non-interactive container (> 40% of the viewport, nothing clickable
    above it): the recorded element is page background, not a control."""
    if step.get("action_type") not in ("click", "hover", "double_click"):
        return False
    if lift_target(raw) is not raw or raw.interactive:
        return False
    wh = _rect(step) or (raw.w, raw.h)
    return wh[0] * wh[1] > 0.4 * _viewport_area(step)


def choose_label(raw: Node, present: set[str], action_type: str, max_up: int = 6,
                 max_down_area: float = 1280 * 720 * 0.25) -> tuple[Node | None, str]:
    """Pick the bid to put in the action, given the (label-agnostic) observation.

    1. nearest interactive ancestor (lift) if printed;
    2. for typing/select actions, a printed text-entry/select descendant;
    3. the nearest printed ancestor within `max_up` levels (a click bubbles up to it);
    4. the first printed descendant of a card-sized raw target (click lands inside the card).
    Never changes the observation, only which printed element the label names.
    """
    while raw.tag in SVG_INNER and raw.parent is not None:   # <path> -> enclosing <svg>
        raw = raw.parent
    cand = lift_target(raw)
    if cand.bid in present:
        return cand, ("lifted" if cand is not raw else "direct")
    if action_type in ("type", "paste", "press_enter", "select"):
        for m in iter_nodes(raw):
            if m.bid in present and (m.role in TEXT_ENTRY or m.tag == "select"):
                return m, "down_entry"
    p, k = raw.parent, 0
    while p is not None and k < max_up and p.tag not in ("body", "html"):
        if p.bid in present:
            return p, "up"
        p, k = p.parent, k + 1
    if raw.w * raw.h <= max_down_area:
        for m in iter_nodes(raw):
            if m is not raw and m.bid in present:
                return m, "down"
    # 5. the first printed node inside the nearest small ancestor (icon next to its label text)
    p, k = raw.parent, 0
    while p is not None and k < 3 and p.tag not in ("body", "html"):
        if 0 < p.w * p.h <= min(max_down_area, 400 * 120):
            for m in iter_nodes(p):
                if m.bid in present and not (m.role in TEXT_ENTRY or m.tag == "select"):
                    return m, "cousin"
        p, k = p.parent, k + 1
    return None, "not_in_obs"


# --------------------------------------------------------------------------------------
# serialisation + pruning (label-agnostic)
# --------------------------------------------------------------------------------------


@dataclass
class PruneCfg:
    max_text_len: int = 120             # truncate any name longer than this
    url_mode: str = "full"              # 'full' (origin-relative, <=100) | 'path' (<=50, no query) | 'none'
    max_static_text: int | None = None  # cap on number of StaticText lines (document order)
    keep_clicky: bool = True            # keep class-hinted clickable elements as [bid] lines
    drop_imgs: bool = False             # drop non-interactive img lines
    max_children: int | None = None     # keep the first N visible children of any element
    collapse_footer: bool = False       # contentinfo landmark -> one summary line
    dedupe_text: bool = True            # drop text already contained in the nearest printed ancestor


CONTAINER_ROLES = {"main", "navigation", "banner", "contentinfo", "form", "search", "complementary",
                   "region", "list", "listbox", "menu", "menubar", "tablist", "tree", "grid", "table",
                   "radiogroup", "group", "toolbar", "row", "rowgroup", "article", "dialog", "alertdialog",
                   "tabpanel", "feed", "figure", "document", "application"}
STRUCT_ROLES = {"main", "navigation", "banner", "contentinfo", "search", "complementary", "dialog",
                "alertdialog", "form", "tablist", "menu", "menubar", "listbox", "radiogroup", "toolbar",
                "grid", "table", "tabpanel"}


def _fmt_url(href: str, page_url: str, mode: str) -> str | None:
    if mode == "none" or not href:
        return None
    from urllib.parse import urlsplit

    try:
        u, p = urlsplit(href), urlsplit(page_url or "")
    except ValueError:
        return None
    strip = lambda h: re.sub(r"^www\d?\.", "", (h or "").lower())  # noqa: E731
    same = (not u.netloc) or strip(u.netloc) == strip(p.netloc)
    if mode == "path":
        s = (u.path or "/") if same else (u.netloc + (u.path or ""))
        return s[:50]
    s = ((u.path or "/") + (("?" + u.query) if u.query else "")) if same else href
    return s[:100]


def serialize(root: Node, title: str, cfg: PruneCfg = PruneCfg(), page_url: str = "") -> tuple[str, set[str]]:
    """Return (text, set of bids present). Pure function of the page + cfg (never the label).

    Rules: invisible subtrees are dropped; interactive elements are printed with their bid;
    structural landmarks are printed when named or non-empty; other named elements become
    `StaticText` lines unless their text is already contained in the nearest printed
    ancestor's text; unnamed layout nodes are skipped and their children promoted.
    """
    lines: list[str] = [f"RootWebArea {_q(title)}"]
    present: set[str] = set()
    static_budget = [cfg.max_static_text if cfg.max_static_text is not None else 10 ** 9]

    def own_name(n: Node) -> str:
        if n.role in CONTAINER_ROLES and n.children:
            return _ws(n.attrs.get("aria-label") or n.attrs.get("title") or "")
        return n.name

    def line(n: Node, shown: str, role: str | None = None) -> str:
        s = f"[{n.bid}] {role or n.role} {_q(shown)}"
        props = list(n.props)
        if hasattr(n, "_url"):
            u = _fmt_url(n._url, page_url, cfg.url_mode)  # type: ignore[attr-defined]
            if u:
                props.append(f"url={_q(u)}")
        if props:
            s += ", " + ", ".join(props)
        return s

    def kids_of(n: Node, depth: int, ctx: str) -> list[str]:
        out: list[str] = []
        ch = n.children
        if cfg.max_children is not None:
            vis = [c for c in ch if c.visible]
            if len(vis) > cfg.max_children:
                for c in vis[: cfg.max_children]:
                    out += rec(c, depth, ctx)
                out.append("\t" * depth + f"StaticText '… {len(vis) - cfg.max_children} more'")
                return out
        for c in ch:
            out += rec(c, depth, ctx)
        return out

    def rec(n: Node, depth: int, ctx: str) -> list[str]:
        if n.tag in ("html", "body"):
            return kids_of(n, depth, ctx)
        if not n.visible:
            return []
        if cfg.collapse_footer and n.role == "contentinfo":
            k = sum(1 for m in iter_nodes(n) if m.interactive and m.visible)
            present.add(n.bid)
            return ["\t" * depth + f"[{n.bid}] contentinfo '', collapsed ({k} links/buttons)"]
        name = own_name(n)
        shown = name if len(name) <= cfg.max_text_len else name[: cfg.max_text_len - 1] + "…"
        nshown = _norm_txt(shown)
        long_container = len(name) > 80 and any(c.name for c in n.children)
        # a non-interactive node whose name is just its descendants' text adds nothing
        derived = bool(name) and bool(n.children) and not n.interactive and cfg.dedupe_text and \
            nshown in _norm_txt(_content_text(n, 2 * len(name) + 20))
        seen = cfg.dedupe_text and bool(nshown) and nshown in ctx
        kind = None
        if n.interactive:
            kind = "full"
        elif n.role in STRUCT_ROLES or (n.role in CONTAINER_ROLES and name):
            kind = "struct"
        elif n.role in ("heading", "LabelText") and name:
            kind = "full"
        elif n.role == "img" and name:
            if not cfg.drop_imgs and not seen:
                kind = "full"
        elif cfg.keep_clicky and n.clicky and name and not long_container and not derived and not seen:
            kind = "full"
        elif name and not long_container and not derived and not seen:
            kind = "text"
        if kind in ("full", "struct"):
            kids = kids_of(n, depth + 1, nshown or ctx)
            if kind == "struct" and not kids and not name:
                return []
            present.add(n.bid)
            return ["\t" * depth + line(n, shown)] + kids
        out: list[str] = []
        child_ctx = ctx
        if kind == "text" and static_budget[0] > 0:
            static_budget[0] -= 1
            out.append("\t" * depth + line(n, shown, "StaticText"))
            present.add(n.bid)
            child_ctx = nshown
        return out + kids_of(n, depth, child_ctx)

    lines += rec(root, 1, "")
    return "\n".join(lines), present


PRUNE_LADDER = [
    PruneCfg(max_text_len=120, url_mode="full"),
    PruneCfg(max_text_len=80, url_mode="path"),
    PruneCfg(max_text_len=60, url_mode="none", drop_imgs=True, collapse_footer=True),
    PruneCfg(max_text_len=60, url_mode="none", drop_imgs=True, collapse_footer=True, max_children=40,
             max_static_text=300),
    PruneCfg(max_text_len=50, url_mode="none", drop_imgs=True, collapse_footer=True, max_children=25,
             max_static_text=150),
    PruneCfg(max_text_len=40, url_mode="none", drop_imgs=True, collapse_footer=True, max_children=12,
             max_static_text=60, keep_clicky=False),
]


def est_tokens(text: str) -> int:
    return int(math.ceil(len(text) / 3.5))


def serialize_budget(root: Node, title: str, budget_tokens: int = 5000,
                     page_url: str = "") -> tuple[str, set[str], int]:
    """Walk down PRUNE_LADDER until the text fits the token budget. Label-agnostic: the level
    depends only on the page's own length."""
    text, present = "", set()
    for lvl, cfg in enumerate(PRUNE_LADDER):
        text, present = serialize(root, title, cfg, page_url)
        if est_tokens(text) <= budget_tokens:
            return text, present, lvl
    return text, present, len(PRUNE_LADDER) - 1


# --------------------------------------------------------------------------------------
# action mapping
# --------------------------------------------------------------------------------------

# WebChain raw action -> BrowserGym high-level action (bid = data-imean-axt-id of the label node)
ACTION_MAP_DOC = {
    "click": "click(bid)",
    "double_click": "dblclick(bid)  (BrowserGym has dblclick; click(bid) if the action set lacks it)",
    "hover": "hover(bid)",
    "type": "fill(bid, input_text)",
    "paste": "fill(bid, input_text)",
    "select": "select_option(bid, input_text)  (bid of the <select>; option list not in the AXTree)",
    "press_enter": "press(bid, 'Enter')",
    "back": "go_back()",
    "launchApp@step0": "none: initial page; env starts at first_href",
    "launchApp@mid": "none: a new tab opened by the previous click (BrowserGym follows new tabs)",
    "drag": "unmappable (slider / range drags; text selection)",
    "copy": "unmappable (copying page text, often into the annotators' own sheet)",
    "right_click": "unmappable",
}


def _js_str(s: str) -> str:
    return json.dumps(s, ensure_ascii=False)


def map_action(step: dict, bid: str | None) -> tuple[str | None, str]:
    """Map a WebChain step to a BrowserGym high-level action string. Returns (action|None, note)."""
    t = step.get("action_type")
    txt = step.get("input_text") or ""
    if txt == "no input text":
        txt = ""
    if t == "launchApp":
        if int(step.get("source_step_index") or 0) == 0:
            return None, "initial_page"
        return None, "new_tab_after_click"
    if t == "back":
        return "go_back()", ""
    if t in ("drag", "copy", "right_click"):
        return None, f"unmappable:{t}"
    if bid is None:
        return None, "target_not_in_obs"
    b = _js_str(bid)
    if t == "click":
        return f"click({b})", ""
    if t == "double_click":
        return f"dblclick({b})", "dblclick"
    if t == "hover":
        return f"hover({b})", ""
    if t in ("type", "paste"):
        return f"fill({b}, {_js_str(txt)})", ("paste_as_fill" if t == "paste" else "")
    if t == "select":
        return f"select_option({b}, {_js_str(txt)})", ""
    if t == "press_enter":
        return f"press({b}, \"Enter\")", ""
    return None, f"unknown:{t}"


# --------------------------------------------------------------------------------------
# rationale
# --------------------------------------------------------------------------------------


def extract_rationale(raw_step_json: str | None) -> str:
    """The per-step rationale lives in raw_step_json['cot_sim'] (model-written, see report)."""
    if not raw_step_json:
        return ""
    try:
        d = json.loads(raw_step_json)
    except Exception:
        return ""
    s = d.get("cot_sim") or ""
    s = re.sub(r"</?(?:think|thought)>", "", s)
    s = re.sub(r"<answer>.*?</answer>", "", s, flags=re.S)
    return s.strip()


# --------------------------------------------------------------------------------------
# step conversion
# --------------------------------------------------------------------------------------


def convert_step(step: dict, js: dict, budget_tokens: int = 5000) -> dict:
    """One WebChain step + its AXTree JSON -> observation text, label and diagnostics.

    The observation (pruned AXTree text) is computed from the page alone; the label is then
    chosen among printed elements (choose_label), so pruning cannot leak the target.
    """
    root, by_bid, title = build_tree(js)
    page_url = step.get("href") or ""
    raw, method = resolve_target(root, step)
    full_text, full_present = serialize(root, title, PRUNE_LADDER[0], page_url)
    pruned_text, present, lvl = serialize_budget(root, title, budget_tokens, page_url)
    at = step.get("action_type")
    area = 0.25 * _viewport_area(step)
    if raw is not None and is_background_click(raw, step):
        lab_full, how_full, lab, how = None, "background_click", None, "background_click"
    elif raw is not None:
        lab_full, how_full = choose_label(raw, full_present, at, max_down_area=area)
        lab, how = choose_label(raw, present, at, max_down_area=area)
    else:
        lab_full, how_full, lab, how = None, "unmatched", None, "unmatched"
    action, note = map_action(step, lab.bid if lab is not None else None)
    if how == "background_click":
        note = "background_click"
    return {
        "trace_uid": step.get("trace_uid"), "step": int(step.get("source_step_index") or 0),
        "action_type": step.get("action_type"), "url": page_url, "title": title,
        "match_method": method, "raw_bid": raw.bid if raw is not None else None,
        "raw_tag": raw.tag if raw is not None else None,
        "label_full": how_full, "label": how, "bid": lab.bid if lab is not None else None,
        "target_role": lab.role if lab is not None else None,
        "in_full": lab_full is not None, "in_pruned": lab is not None,
        "full_chars": len(full_text), "pruned_chars": len(pruned_text), "prune_level": lvl,
        "n_nodes": len(by_bid), "action": action, "action_note": note,
        "axtree": pruned_text,
    }


def _pct(xs: list[float], p: float) -> float:
    if not xs:
        return float("nan")
    xs = sorted(xs)
    k = (len(xs) - 1) * p
    lo, hi = math.floor(k), math.ceil(k)
    return xs[lo] + (xs[hi] - xs[lo]) * (k - lo)


def length_stats(chars: list[int]) -> dict:
    toks = [c / 3.5 for c in chars]
    return {"n": len(chars), "median_chars": int(statistics.median(chars)) if chars else 0,
            "p90_chars": int(_pct(chars, 0.9)), "max_chars": max(chars) if chars else 0,
            "median_tok": int(statistics.median(toks)) if toks else 0, "p90_tok": int(_pct(toks, 0.9)),
            "max_tok": int(max(toks)) if toks else 0,
            "share_le_5k_tok": round(sum(t <= 5000 for t in toks) / max(1, len(toks)), 3)}


NO_OBS_ACTIONS = ("launchApp", "back", "drag", "copy", "right_click")


def convert_trace_rows(rows: list[dict], budget_tokens: int = 5000, cache_dir: Path = AXT_DIR) -> list[dict]:
    """Convert the raw step rows of one trajectory (sorted by source_step_index)."""
    recs = []
    for step in rows:
        base = {"trace_uid": step["trace_uid"], "step": int(step["source_step_index"]),
                "action_type": step["action_type"], "has_axt": False}
        url = step.get("ax_tree_url") or ""
        if step["action_type"] in NO_OBS_ACTIONS:
            a, note = map_action(step, None)
            recs.append({**base, "action": a, "action_note": note})
            continue
        js = load_axt(url, cache_dir) if url else None
        if js is None:
            recs.append({**base, "action": None, "action_note": "no_axtree" if not url else "axtree_not_cached"})
            continue
        r = convert_step(step, js, budget_tokens)
        r["has_axt"] = True
        r["rationale"] = extract_rationale(step.get("raw_step_json"))
        r["cot_source"] = step.get("cot_source")
        recs.append(r)
    return recs


def convert_plan(plan_path: Path, out_jsonl: Path | None = None, budget_tokens: int = 5000) -> dict:
    plan = json.loads(Path(plan_path).read_text(encoding="utf-8"))
    acts = load_actions(ACTION_COLUMNS + ["raw_step_json"], trace_uids=plan["trace_uids"])
    recs: list[dict] = []
    for _, g in acts.groupby("trace_uid", sort=False):
        recs += convert_trace_rows(g.to_dict("records"), budget_tokens)
    if out_jsonl:
        out_jsonl.parent.mkdir(parents=True, exist_ok=True)
        with out_jsonl.open("w", encoding="utf-8") as f:
            for r in recs:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
    return summarize(recs)


def describe_step(step: dict) -> str:
    """Human-readable history line for any raw step (also those without a usable label)."""
    t = step.get("action_type")
    val = _ws(step.get("value") or "")[:60]
    txt = step.get("input_text") or ""
    txt = "" if txt == "no input text" else _ws(txt)[:60]
    if t == "launchApp":
        return f"opened {step.get('href') or ''}"[:120]
    if t == "back":
        return "go_back()"
    if t in ("type", "paste"):
        return f"typed {_q(txt)}"
    if t == "select":
        return f"selected {_q(txt)}"
    if t == "press_enter":
        return "pressed Enter"
    return f"{t} {_q(val)}" if val else f"{t} (unlabelled element)"


def build_examples(acts, traces, budget_tokens: int = 5000, cache_dir: Path = AXT_DIR) -> list[dict]:
    """Text-only SFT steps: goal + action history + pruned AXTree -> BrowserGym action.
    Only steps whose label element is printed in the observation are emitted; every step
    (usable or not) still appears in later steps' history."""
    goal = traces.set_index("uid")["query"].to_dict()
    out = []
    for uid, g in acts.groupby("trace_uid", sort=False):
        rows = g.to_dict("records")
        recs = convert_trace_rows(rows, budget_tokens, cache_dir)
        history: list[str] = []
        for step, r in zip(rows, recs):
            if r.get("action") and r.get("has_axt"):
                out.append({"uid": f"{uid}::s{r['step']:02d}", "goal": goal.get(uid, ""), "url": r["url"],
                            "history": list(history), "axtree": r["axtree"], "action": r["action"],
                            "orig_rationale": r.get("rationale", ""), "cot_source": r.get("cot_source"),
                            "prune_level": r["prune_level"], "est_tokens": est_tokens(r["axtree"])})
            if r.get("action_note") == "initial_page":
                continue
            history.append(r["action"] if r.get("action") else "# " + describe_step(step))
    return out


def summarize(recs: list[dict]) -> dict:
    from collections import Counter

    ax = [r for r in recs if r.get("has_axt")]
    n = max(1, len(ax))
    return {
        "steps": len(recs), "steps_with_axt": len(ax),
        "match_methods": dict(Counter(r["match_method"] for r in ax)),
        "matched_rate": round(sum(r["raw_bid"] is not None for r in ax) / n, 3),
        "in_full_rate": round(sum(r["in_full"] for r in ax) / n, 3),
        "in_pruned_rate": round(sum(r["in_pruned"] for r in ax) / n, 3),
        "label_how_pruned": dict(Counter(r["label"] for r in ax)),
        "full_len": length_stats([r["full_chars"] for r in ax]),
        "pruned_len": length_stats([r["pruned_chars"] for r in ax]),
        "prune_levels": dict(sorted(Counter(r["prune_level"] for r in ax).items())),
        "action_notes": dict(Counter(r["action_note"] or "ok" for r in recs)),
        "action_types": dict(Counter(r["action_type"] for r in recs)),
        "usable_steps": sum(1 for r in recs if r.get("action")),
    }


# --------------------------------------------------------------------------------------
# CLI
# --------------------------------------------------------------------------------------


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(prog="webchain")
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("metadata")
    s = sub.add_parser("sample")
    s.add_argument("--n", type=int, default=40)
    s.add_argument("--seed", type=int, default=0)
    s.add_argument("--cap", type=int, default=25)
    s.add_argument("--out", type=Path, default=RAW_DIR / "sample_plan.json")
    f = sub.add_parser("fetch")
    f.add_argument("plan", type=Path)
    f.add_argument("--rate", type=float, default=2.0)
    f.add_argument("--workers", type=int, default=4)
    c = sub.add_parser("convert")
    c.add_argument("plan", type=Path)
    c.add_argument("--out", type=Path, default=RAW_DIR / "sample_steps.jsonl")
    c.add_argument("--budget", type=int, default=5000)
    e = sub.add_parser("examples")
    e.add_argument("plan", type=Path)
    e.add_argument("--out", type=Path, default=RAW_DIR / "sample_examples.jsonl")
    e.add_argument("--budget", type=int, default=5000)
    args = ap.parse_args(argv)
    if args.cmd == "examples":
        plan = json.loads(args.plan.read_text(encoding="utf-8"))
        acts = load_actions(ACTION_COLUMNS + ["raw_step_json"], trace_uids=plan["trace_uids"])
        ex = build_examples(acts, load_traces(), args.budget)
        args.out.parent.mkdir(parents=True, exist_ok=True)
        with args.out.open("w", encoding="utf-8") as fh:
            for row in ex:
                fh.write(json.dumps(row, ensure_ascii=False) + "\n")
        print(f"{len(ex)} examples -> {args.out}")
        return
    if args.cmd == "metadata":
        print(download_metadata())
    elif args.cmd == "sample":
        plan = make_plan(args.n, args.seed, args.cap, args.out)
        print(f"{len(plan['trace_uids'])} traces, {len(plan['urls'])} AXTree URLs -> {args.out}")
    elif args.cmd == "fetch":
        plan = json.loads(args.plan.read_text(encoding="utf-8"))
        print(json.dumps(fetch_axtrees(plan["urls"], rate_per_s=args.rate, workers=args.workers), indent=1))
    elif args.cmd == "convert":
        print(json.dumps(convert_plan(args.plan, args.out, args.budget), indent=1, default=str))


if __name__ == "__main__":
    main()
