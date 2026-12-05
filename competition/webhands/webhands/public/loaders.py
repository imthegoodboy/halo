"""Stream public web-agent trajectory datasets into one intermediate schema.

Every loader yields trajectories shaped like this:

    {"source", "traj_id", "site", "domain", "goal", "success": bool | None, "license",
     "steps": [{"url", "obs_text", "obs_kind": "axtree" | "html" | None,
                "action": {"name", "args"}, "raw_action", "thought": str | None}],
     "meta": {...}}          # optional, source-specific extras (split, generator model, judge verdict, ...)

`raw_action` is always a string in the source's own action syntax. `action` is normalized to
BrowserGym-style names:

    click(bid) fill(bid, value) select_option(bid, options) hover(bid) press(bid?, key) scroll(dx, dy)
    go_back() go_forward() goto(url) new_tab() tab_focus(index) tab_close()
    send_msg_to_user(text) report_infeasible(reason) noop()

Two extra names mark actions that do not fit: "other" (valid in the source, no BrowserGym equivalent,
e.g. upload_file; args keep the source name) and "invalid" (the source action could not be parsed).
Lossy mappings carry args["approx_from"] (e.g. focus -> click, clear -> fill ""). WebArena-style
`type [id] [text] [1]` maps to fill(...) with args["press_enter_after"] = True; expand it to
fill + press(bid, "Enter") downstream if needed.

Steps with obs_text None are steps whose observation the source does not include (Synatra past
actions, ADP's synthetic first `goto` and final `<finish>` message for Mind2Web).

Raw files live under data/public/raw/ (see SOURCES for exact paths). Loaders read whatever subset
is present (full files, parquet conversions, or partial "head" range downloads; a truncated last
line is skipped).

Usage:
    from webhands.public.loaders import SOURCES, iter_source
    for traj in iter_source("nnetnav-live", limit=10): ...
"""

from __future__ import annotations

import ast
import hashlib
import json
import re
import warnings
from pathlib import Path
from typing import Callable, Iterable, Iterator
from urllib.parse import urlsplit

RAW = Path(__file__).resolve().parents[2] / "data" / "public" / "raw"

LIC_CC_BY = "CC-BY-4.0"
LIC_CC_BY_SA = "CC-BY-SA-4.0"
LIC_APACHE = "Apache-2.0"
LIC_MIT = "MIT"

# --------------------------------------------------------------------------------------------
# Sites and domains
# --------------------------------------------------------------------------------------------

# WebArena self-hosted apps, identified by port (hosts are throwaway EC2 names or localhost).
WEBARENA_PORTS = {
    "7770": "shopping", "7780": "shopping_admin", "8023": "gitlab", "9999": "reddit",
    "3000": "map", "8888": "wikipedia", "4399": "homepage", "8080": "map_tiles",
}
WEBARENA_DOMAINS = {
    "shopping": "Shopping", "shopping_admin": "Admin/CMS", "gitlab": "Developer", "reddit": "Social/Forum",
    "map": "Maps/Travel", "map_tiles": "Maps/Travel", "wikipedia": "Reference", "homepage": "Other",
}
GOBROWSE_DOMAIN_TO_SITE = {"map": "map", "shopping": "shopping", "shopping_admin": "shopping_admin",
                           "gitlab": "gitlab", "reddit": "reddit"}
# Coarse domains for frequent live sites (NNetNav-live); anything else gets domain None.
LIVE_DOMAINS = {
    "google.com": "Search", "bing.com": "Search", "duckduckgo.com": "Search", "wikipedia.org": "Reference",
    "en.wikipedia.org": "Reference", "wolframalpha.com": "Reference", "britannica.com": "Reference",
    "github.com": "Developer", "stackoverflow.com": "Developer", "huggingface.co": "Developer",
    "arxiv.org": "Reference", "scholar.google.com": "Reference", "openreview.net": "Reference",
    "amazon.com": "Shopping", "ebay.com": "Shopping", "target.com": "Shopping", "walmart.com": "Shopping",
    "etsy.com": "Shopping", "bestbuy.com": "Shopping", "ikea.com": "Shopping", "apple.com": "Shopping",
    "booking.com": "Travel", "expedia.com": "Travel", "kayak.com": "Travel", "tripadvisor.com": "Travel",
    "airbnb.com": "Travel", "google.com/maps": "Travel", "openstreetmap.org": "Travel", "maps.google.com": "Travel",
    "allrecipes.com": "Food", "yelp.com": "Food", "foodnetwork.com": "Food", "seriouseats.com": "Food",
    "imdb.com": "Entertainment", "rottentomatoes.com": "Entertainment", "spotify.com": "Entertainment",
    "youtube.com": "Entertainment", "espn.com": "Sports", "sports.yahoo.com": "Sports", "nba.com": "Sports",
    "coursera.org": "Education", "edx.org": "Education", "khanacademy.org": "Education",
    "nytimes.com": "News", "bbc.com": "News", "cnn.com": "News", "reuters.com": "News", "theguardian.com": "News",
    "reddit.com": "Social/Forum", "x.com": "Social/Forum", "twitter.com": "Social/Forum",
    "weather.com": "Weather", "accuweather.com": "Weather", "zillow.com": "Housing", "redfin.com": "Housing",
    "indeed.com": "Jobs", "linkedin.com": "Jobs", "webmd.com": "Health", "mayoclinic.org": "Health",
}

_ROOT_URL_RE = re.compile(r"RootWebArea\s+'.*?',[^\n]*?\burl='([^']*)'")


def url_from_axtree(axtree: str | None) -> str | None:
    """BrowserGym/WebArena trees put the page URL on the RootWebArea line."""
    if not axtree:
        return None
    m = _ROOT_URL_RE.search(axtree[:3000])
    return m.group(1) if m else None


def site_of(url: str | None) -> str | None:
    """Host without www. for live sites; the WebArena app name for self-hosted ports."""
    if not url:
        return None
    try:
        parts = urlsplit(url if "://" in url else "http://" + url)
    except ValueError:
        return None
    host = (parts.hostname or "").lower()
    if not host:
        return None
    try:
        port = str(parts.port) if parts.port else ""
    except ValueError:  # malformed port, e.g. "host:blank"
        port = ""
    internal = host.endswith(".amazonaws.com") or host in ("localhost", "127.0.0.1") or host.startswith(("10.", "192.168."))
    if port in WEBARENA_PORTS and internal:
        return WEBARENA_PORTS[port]
    if internal:
        return f"internal:{port or '?'}"
    return host[4:] if host.startswith("www.") else host


def domain_of(site: str | None) -> str | None:
    if not site:
        return None
    if site in WEBARENA_DOMAINS:
        return WEBARENA_DOMAINS[site]
    if site in LIVE_DOMAINS:
        return LIVE_DOMAINS[site]
    parts = site.split(".")
    for i in range(1, len(parts) - 1):
        if ".".join(parts[i:]) in LIVE_DOMAINS:
            return LIVE_DOMAINS[".".join(parts[i:])]
    return None


# --------------------------------------------------------------------------------------------
# Action normalization
# --------------------------------------------------------------------------------------------

def act(name: str, **args) -> dict:
    return {"name": name, "args": {k: v for k, v in args.items() if v is not None}}


def _bid(x) -> str | None:
    if x is None:
        return None
    s = str(x).strip().strip("[]\"' ")
    return s or None


_INFEASIBLE = {"n/a", "$n/a", "na", "none", "infeasible", "not applicable"}


def _final_answer(text) -> dict:
    if text is not None and not isinstance(text, str):  # e.g. stop(answer=["a", "b"])
        text = ", ".join(map(str, text)) if isinstance(text, (list, tuple)) else str(text)
    t = (text or "").strip()
    if t.lower() in _INFEASIBLE:
        return act("report_infeasible", reason=t)
    return act("send_msg_to_user", text=t)


def _key(k: str | None) -> str | None:
    if k is None:
        return None
    k = str(k).strip().strip("[]\"' ")
    return re.sub(r"(?i)\bctrl\b", "Control", k)


def parse_webarena_action(s: str | None) -> dict:
    """WebArena / NNetNav syntax: `click [12]`, `type [5] [text] [1]`, `scroll [down]`, `stop [answer]`."""
    if not s or not s.strip():
        return act("invalid", raw=s)
    s = s.strip()
    m = re.match(r"([A-Za-z_]+)\s*(.*)$", s, re.S)
    if not m:
        return act("invalid", raw=s)
    verb, rest = m.group(1).lower(), m.group(2).strip()
    first = re.match(r"\[(.*?)\]", rest, re.S)
    a1 = first.group(1).strip() if first else None
    if verb == "click":
        return act("click", bid=_bid(a1)) if a1 else act("invalid", raw=s)
    if verb == "hover":
        return act("hover", bid=_bid(a1)) if a1 else act("invalid", raw=s)
    if verb == "type":
        mm = re.match(r"\[(.*?)\]\s*\[(.*)\]\s*\[([01])\]\s*$", rest, re.S)
        if mm:
            return act("fill", bid=_bid(mm.group(1)), value=mm.group(2), press_enter_after=mm.group(3) == "1")
        mm = re.match(r"\[(.*?)\]\s*\[(.*)\]\s*$", rest, re.S)
        if mm:  # WebArena default: Enter is pressed after typing
            return act("fill", bid=_bid(mm.group(1)), value=mm.group(2), press_enter_after=True)
        return act("invalid", raw=s)
    if verb == "press":
        return act("press", key=_key(a1)) if a1 else act("invalid", raw=s)
    if verb == "scroll":
        d = (a1 or rest or "down").lower()
        return act("scroll", dx=0, dy=-500 if "up" in d else 500)
    if verb == "new_tab":
        return act("new_tab")
    if verb == "tab_focus":
        try:
            return act("tab_focus", index=int(_bid(a1)))
        except (TypeError, ValueError):
            return act("invalid", raw=s)
    if verb in ("close_tab", "tab_close"):
        return act("tab_close")
    if verb == "goto":
        return act("goto", url=a1) if a1 else act("invalid", raw=s)
    if verb == "go_back":
        return act("go_back")
    if verb == "go_forward":
        return act("go_forward")
    if verb == "stop":
        mm = re.match(r"\[(.*)\]\s*$", rest, re.S)
        return _final_answer(mm.group(1) if mm else rest)
    if verb == "noop":
        return act("noop")
    return act("invalid", raw=s)


def _call(s: str):
    """Parse one python-style call `name(a, k=v)` into (name, args, kwargs); None if not parseable."""
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", SyntaxWarning)  # model-written strings with stray backslashes
            node = ast.parse(s.strip(), mode="eval").body
    except (SyntaxError, ValueError):
        return None
    if not isinstance(node, ast.Call) or not isinstance(node.func, ast.Name):
        return None
    def lit(n):  # bare identifiers such as Synatra's scroll(down) become strings
        return n.id if isinstance(n, ast.Name) else ast.literal_eval(n)

    try:
        args = [lit(a) for a in node.args]
        kwargs = {k.arg: lit(k.value) for k in node.keywords if k.arg}
    except (ValueError, SyntaxError, TypeError):
        return None
    return node.func.id, args, kwargs


def _pick(args: list, kwargs: dict, i: int, *names):
    for n in names:
        if n in kwargs:
            return kwargs[n]
    return args[i] if len(args) > i else None


def normalize_call(name: str, args: list, kwargs: dict) -> dict:
    """Map a BrowserGym-like / ADP / Synatra function call to the normalized action."""
    n = name.lower()
    g = lambda i, *names: _pick(args, kwargs, i, *names)  # noqa: E731
    bid = lambda: _bid(g(0, "bid", "element_id"))  # noqa: E731
    if n == "click":
        button = g(1, "button")
        return act("click", bid=bid(), button=button if button not in (None, "left") else None)
    if n == "dblclick":
        return act("click", bid=bid(), approx_from="dblclick")
    if n == "focus":
        return act("click", bid=bid(), approx_from="focus")
    if n == "fill":
        return act("fill", bid=bid(), value=g(1, "value", "text", "content"))
    if n == "clear":
        return act("fill", bid=bid(), value="", approx_from="clear")
    if n == "type":
        b = bid()
        enter = g(2, "press_enter_after")
        enter = {"1": True, "0": False, 1: True, 0: False, True: True, False: False}.get(enter) if not isinstance(enter, (list, dict)) else None
        return act("fill", bid=b, value=g(1, "value", "text", "content"),
                   element_name=None if b else g(0, "element"), press_enter_after=enter)
    if n in ("select_option", "select"):
        return act("select_option", bid=bid(), options=g(1, "options", "value"))
    if n == "hover":
        return act("hover", bid=bid())
    if n == "press":
        if len(args) >= 2 or "bid" in kwargs:
            return act("press", bid=_bid(g(0, "bid")), key=_key(g(1, "key_comb", "key")))
        return act("press", key=_key(g(0, "key_comb", "key")))
    if n in ("keyboard_press", "key_press"):
        return act("press", key=_key(g(0, "key", "key_comb")))
    if n == "scroll":
        if "direction" in kwargs or (args and isinstance(args[0], str) and args[0].lower() in ("up", "down")):
            d = str(g(0, "direction")).lower()
            return act("scroll", dx=0, dy=-500 if d == "up" else 500)
        try:
            return act("scroll", dx=float(g(0, "delta_x", "dx") or 0), dy=float(g(1, "delta_y", "dy") or 0))
        except (TypeError, ValueError):
            return act("invalid", raw=f"{name}{tuple(args)}{kwargs}")
    if n == "go_back":
        return act("go_back")
    if n == "go_forward":
        return act("go_forward")
    if n == "goto":
        return act("goto", url=g(0, "url"))
    if n == "new_tab":
        return act("new_tab", url=g(0, "url"))
    if n == "click_and_type":
        return act("fill", bid=bid(), value=g(1, "value", "text", "content"), approx_from="click_and_type")
    if n in ("tab_focus", "switch_tab"):
        idx = g(0, "index", "page_number", "tab_index")
        try:
            return act("tab_focus", index=int(idx))
        except (TypeError, ValueError):
            return act("invalid", raw=f"{name}({idx})")
    if n in ("tab_close", "close_tab"):
        return act("tab_close")
    if n == "send_msg_to_user":
        return _final_answer(g(0, "text"))
    if n == "report_infeasible":
        return act("report_infeasible", reason=g(0, "reason"))
    if n in ("stop", "finish", "answer"):
        return _final_answer(g(0, "answer", "text"))
    if n == "noop":
        return act("noop")
    return act("other", source_name=name, args=list(args) or None, kwargs=kwargs or None)


_ONE_STR_ARG = re.compile(r"^([A-Za-z_]+)\(\s*(['\"])(.*)\2\s*\)$", re.S)
_UNQUOTED_GOTO = re.compile(r"^goto\(\s*(https?://[^\s'\")]+)\s*\)$")


def _lenient_call(s: str):
    """Recover the first action from malformed model output. Returns (call, n_calls) or (None, 0)."""
    s2 = s.strip().rstrip("}").strip()
    parts = [p for p in re.split(r"\n|\\n", s2) if p.strip()]
    if len(parts) > 1:
        c = _call(parts[0])
        if c:
            return c, len(parts)
    if re.fullmatch(r"[A-Za-z_]+", s2):  # bare `noop`
        return (s2, [], {}), 1
    c = _call(s2)
    if c:
        return c, 1
    m = _ONE_STR_ARG.match(s2)  # unescaped quote inside a single string argument
    if m:
        return (m.group(1), [m.group(3)], {}), 1
    m = _UNQUOTED_GOTO.match(s2)
    if m:
        return ("goto", [m.group(1)], {}), 1
    return None, 0


def parse_call_action(s: str | None) -> dict:
    """BrowserGym python action string, e.g. click('149'). Multi-line strings use the first call.
    Malformed strings recovered by _lenient_call carry args['lenient'] = True."""
    if not s or not s.strip():
        return act("invalid", raw=s)
    lines = [ln for ln in s.strip().splitlines() if ln.strip() and not ln.strip().startswith("#")]
    c = _call(lines[0]) if lines else None
    n_calls, lenient = len(lines), False
    if c is None:
        c = _call(s.strip())
        n_calls = 1
    if c is None:
        c, n_calls = _lenient_call(s)
        lenient = True
    if c is None:
        return act("invalid", raw=s)
    out = normalize_call(*c)
    if n_calls > 1:
        out["args"]["n_calls"] = n_calls
    if lenient:
        out["args"]["lenient"] = True
    return out


# --------------------------------------------------------------------------------------------
# File helpers
# --------------------------------------------------------------------------------------------

def iter_jsonl(paths: Iterable[Path]) -> Iterator[dict]:
    """JSON lines; tolerates a truncated final line (partial range downloads)."""
    for p in paths:
        with open(p, encoding="utf-8", errors="replace") as f:
            for line in f:
                if not line.strip():
                    continue
                try:
                    yield json.loads(line)
                except json.JSONDecodeError:
                    continue


def iter_parquet_rows(paths: Iterable[Path], columns: list[str] | None = None, batch_size: int = 64) -> Iterator[dict]:
    import pyarrow.parquet as pq
    for p in paths:
        pf = pq.ParquetFile(p)
        cols = [c for c in columns if c in pf.schema_arrow.names] if columns else None
        for batch in pf.iter_batches(batch_size=batch_size, columns=cols):
            yield from batch.to_pylist()


def _first_existing(*globs: str) -> list[Path]:
    for pattern in globs:
        hits = sorted(RAW.glob(pattern))
        if hits:
            return hits
    return []


def _clean(s: str | None) -> str | None:
    if s is None:
        return None
    s = s.strip()
    return s or None


def _traj(source, traj_id, goal, steps, license_, site=None, domain=None, success=None, meta=None) -> dict:
    if site is None:
        for st in steps:
            site = site_of(st.get("url"))
            if site:
                break
    return {"source": source, "traj_id": traj_id, "site": site, "domain": domain or domain_of(site), "goal": goal,
            "success": success, "license": license_, "steps": steps, "meta": meta or {}}


def _step(url, obs_text, obs_kind, action, raw_action, thought) -> dict:
    return {"url": url, "obs_text": obs_text, "obs_kind": obs_kind if obs_text is not None else None,
            "action": action, "raw_action": raw_action, "thought": _clean(thought)}


# --------------------------------------------------------------------------------------------
# ADP standardized format (neulab/agent-data-collection, {subset}/full_std.jsonl)
# --------------------------------------------------------------------------------------------

ADP_LICENSES = {"mind2web": LIC_CC_BY, "nnetnav-live": LIC_APACHE, "nnetnav-wa": LIC_APACHE,
                "go-browse-wa": LIC_MIT, "synatra": LIC_CC_BY_SA}
_XPATH_BID = re.compile(r"backend_node_id\s*=\s*['\"]?(\d+)")
_GOAL_PATTERNS = [
    re.compile(r"You are given the following objective:\s*(.*?)\n\s*Examine the current web page", re.S),
    re.compile(r"Objective:\s*(.*)$", re.S),
    re.compile(r"Go to the website \S+ and\s+(.*)$", re.S),
]


def _jv(v):
    """ADP kwargs are JSON-encoded strings ('\"89\"'); decode when possible."""
    if isinstance(v, str):
        try:
            return json.loads(v)
        except (json.JSONDecodeError, ValueError):
            return v
    return v


def _adp_action(item: dict) -> tuple[dict, str]:
    if item["class_"] == "message_action":
        text = item.get("content") or ""
        m = re.search(r"<finish>(.*?)</finish>", text, re.S)
        return _final_answer(m.group(1) if m else text), f"message_action: {text}"
    fn = item.get("function") or ""
    kw = {k: _jv(v) for k, v in (item.get("kwargs") or {}).items()}
    raw = f"{fn}({', '.join(f'{k}={json.dumps(v, ensure_ascii=False)}' for k, v in kw.items())})"
    if "xpath" in kw and "bid" not in kw:
        m = _XPATH_BID.search(str(kw["xpath"]))
        kw["bid"] = m.group(1) if m else None
        kw.pop("xpath")
    if fn == "type":
        # press_enter_after in ADP nnetnav std is unreliable (see SCOUT.md); keep only clean 0/1 values.
        pe = item.get("kwargs", {}).get("press_enter_after")
        kw["press_enter_after"] = {"0": "0", "1": "1"}.get(str(pe).strip())
    return normalize_call(fn, [], kw), raw


def load_adp(subset: str, limit: int | None = None) -> Iterator[dict]:
    paths = _first_existing(f"adp/{subset}/full_std.jsonl")
    source = f"adp/{subset}"
    n = 0
    for rec in iter_jsonl(paths):
        details = rec.get("details") or {}
        content = rec.get("content") or []
        goal = details.get("task_description")
        if not goal:
            first = next((c.get("content") for c in content if c["class_"] == "text_observation"), "") or ""
            goal = first.strip()
            for pat in _GOAL_PATTERNS:
                m = pat.search(first)
                if m:
                    goal = m.group(1).strip()
                    break
        steps, pending = [], None
        for c in content:
            if c["class_"] == "web_observation":
                pending = c
            elif c["class_"] in ("api_action", "message_action"):
                obs_text = obs_kind = url = None
                if pending is not None:
                    if pending.get("axtree"):
                        obs_text, obs_kind = pending["axtree"], "axtree"
                    elif pending.get("html"):
                        obs_text, obs_kind = pending["html"], "html"
                    url = pending.get("url") or url_from_axtree(pending.get("axtree"))
                action, raw = _adp_action(c)
                steps.append(_step(url or None, obs_text, obs_kind, action, raw, c.get("description")))
                pending = None
        site = details.get("website") or None
        meta = {"adp_id": rec.get("id"), **{k: v for k, v in details.items() if k not in ("task_description", "website")}}
        yield _traj(source, f"{source}:{rec.get('id')}", goal, steps, ADP_LICENSES.get(subset),
                    site=site, domain=details.get("domain"), meta=meta)
        n += 1
        if limit and n >= limit:
            return


# --------------------------------------------------------------------------------------------
# Mind2Web original (osunlp/Mind2Web): data/train/train_*.json, test splits from test.zip
# --------------------------------------------------------------------------------------------

def _m2w_files() -> list[tuple[str, Path]]:
    out = [("train", p) for p in sorted(RAW.glob("mind2web/data/train/*.json"))]
    for split in ("test_task", "test_website", "test_domain"):
        out += [(split, p) for p in sorted(RAW.glob(f"mind2web/test/**/{split}/*.json"))]
    return out


def _iter_json_array(path: Path) -> Iterator[dict]:
    try:
        import ijson
        with open(path, "rb") as f:
            yield from ijson.items(f, "item")
    except ImportError:
        with open(path, encoding="utf-8") as f:
            yield from json.load(f)


_M2W_OPS = {"CLICK": "click", "TYPE": "fill", "SELECT": "select_option", "HOVER": "hover", "ENTER": "press"}


def load_mind2web(limit: int | None = None, html_field: str = "cleaned_html", splits: tuple[str, ...] | None = None) -> Iterator[dict]:
    """Human demonstrations; HTML observations only; no URLs, thoughts or success labels."""
    n = 0
    for split, path in _m2w_files():
        if splits and split not in splits:
            continue
        for task in _iter_json_array(path):
            steps = []
            reprs = task.get("action_reprs") or []
            for i, a in enumerate(task.get("actions") or []):
                op = a.get("operation") or {}
                if isinstance(op, str):
                    op = json.loads(op)
                orig = (op.get("original_op") or op.get("op") or "").upper()
                value = op.get("value") or ""
                pos = a.get("pos_candidates") or []
                pos = [json.loads(p) if isinstance(p, str) else p for p in pos]
                target = next((p for p in pos if p.get("is_original_target")), pos[0] if pos else None)
                bid = str(target["backend_node_id"]) if target else None
                kind = _M2W_OPS.get(orig, "invalid")
                if kind == "click":
                    action = act("click", bid=bid)
                elif kind == "fill":
                    action = act("fill", bid=bid, value=value)
                elif kind == "select_option":
                    action = act("select_option", bid=bid, options=value)
                elif kind == "hover":
                    action = act("hover", bid=bid)
                elif kind == "press":
                    action = act("press", bid=bid, key="Enter")
                else:
                    action = act("invalid", raw=json.dumps(op))
                raw = json.dumps({"op": op.get("op"), "original_op": op.get("original_op"), "value": value,
                                  "target": bid, "repr": reprs[i] if i < len(reprs) else None}, ensure_ascii=False)
                steps.append(_step(None, a.get(html_field), "html", action, raw, None))
            site = task.get("website")
            yield _traj("mind2web", f"mind2web:{task.get('annotation_id')}", task.get("confirmed_task"), steps, LIC_CC_BY,
                        site=site, domain=task.get("domain"),
                        meta={"split": split, "subdomain": task.get("subdomain"), "human_demo": True})
            n += 1
            if limit and n >= limit:
                return


# --------------------------------------------------------------------------------------------
# NNetNav raw (stanfordnlp/nnetnav-live, stanfordnlp/nnetnav-wa): one row per step
# --------------------------------------------------------------------------------------------

_NN_CODE = re.compile(r"```\s*(.*?)\s*```", re.S)
_NN_SUMMARY = re.compile(r"\s*(So\s+)?[Ii]n summary,? (my|the) next action (I will perform|should be) is?:?\s*$", re.S)
_NN_PREV_ITEM = re.compile(r"^\s*(\d+):\s*(.*)$", re.M)


def _nn_files(variant: str) -> list[tuple[str, Path]]:
    out = []
    for split in ("train", "test"):
        out += [(split, p) for p in sorted(RAW.glob(f"nnetnav/{variant}/default/{split}/*.parquet"))]
    if not out:
        out = [("train", p) for p in sorted(RAW.glob(f"nnetnav/{variant}/*.jsonl"))]
    if not out:
        out = [("train(head)", p) for p in sorted(RAW.glob(f"adp_rawhead/nnetnav-{variant}.head.jsonl"))]
    return out


def _nn_rows(variant: str) -> Iterator[tuple[str, dict]]:
    for split, p in _nn_files(variant):
        rows = iter_parquet_rows([p], ["id", "messages", "dataset"]) if p.suffix == ".parquet" else iter_jsonl([p])
        for r in rows:
            yield split, r


def _nn_parse_user(u: str) -> dict:
    obs_start = u.find("OBSERVATION:")
    i_url, i_obj, i_prev = u.rfind("\nURL: "), u.rfind("\nOBJECTIVE: "), u.rfind("\nPREVIOUS ACTIONS:")
    obs = u[obs_start + len("OBSERVATION:"):i_url if i_url > 0 else None].strip("\n") if obs_start >= 0 else None
    url = u[i_url + 6:i_obj].strip() if 0 < i_url < i_obj else None
    goal = u[i_obj + 12:i_prev].strip() if 0 < i_obj < i_prev else None
    prev = [m.group(2).strip() for m in _NN_PREV_ITEM.finditer(u[i_prev:])] if i_prev > 0 else []
    prev = [p for p in prev if p != "None"]
    return {"obs": obs, "url": url, "goal": goal, "prev": prev}


def _nn_parse_output(o: str) -> tuple[str | None, str | None]:
    """First fenced segment that parses as an action. Splitting on ``` (instead of pairing fences)
    handles outputs like "```reasoning```stop [x]``````" and stray 4-6 backtick runs."""
    segs = [x.strip().strip("`").strip() for x in (o or "").split("```")]
    inside = segs[1::2] + segs[2::2]  # fenced segments first, then text after the first fence
    valid = [b for b in inside if b and parse_webarena_action(b)["name"] != "invalid"]
    blocks = [b.strip() for b in _NN_CODE.findall(o or "")]
    action = valid[0] if valid else (blocks[0] if blocks else None)
    head = (o or "").split("```")[0]
    thought = _NN_SUMMARY.sub("", head).strip()
    return action, thought or None


def _same_action(label: str | None, executed: str | None) -> bool | None:
    if executed is None:
        return None
    if label is None:
        return False
    a = label.split()[:2]
    b = re.sub(r"\s+where \[.*$", "", executed, flags=re.S).split()[:2]
    return a == b


def load_nnetnav(variant: str, limit: int | None = None) -> Iterator[dict]:
    """Group contiguous rows by task id. The label is the model output; the executed action is the next
    row's last PREVIOUS ACTIONS entry. meta['label_matches_exec'] records agreement per step."""
    source = f"nnetnav-{variant}"
    n = 0

    def flush(split, tid, rows):
        steps, matches, goal = [], [], None
        parsed = [_nn_parse_user(next((m["content"] for m in r["messages"] if m["role"] == "user"), "")) for r in rows]
        for i, (r, pu) in enumerate(zip(rows, parsed)):
            out = next((m["content"] for m in r["messages"] if m["role"] == "assistant"), "")
            raw, thought = _nn_parse_output(out)
            goal = goal or pu["goal"]
            steps.append(_step(pu["url"], pu["obs"], "axtree", parse_webarena_action(raw), raw, thought))
            executed = parsed[i + 1]["prev"][-1] if i + 1 < len(parsed) and parsed[i + 1]["prev"] else None
            matches.append(_same_action(raw, executed))
        return _traj(source, f"{source}:{split}:{tid}", goal, steps, LIC_APACHE,
                     meta={"split": split, "dataset": rows[0].get("dataset"), "label_matches_exec": matches})

    cur_key, buf = None, []
    for split, r in _nn_rows(variant):
        key = (split, r["id"])
        if key != cur_key and buf:
            yield flush(cur_key[0], cur_key[1], buf)
            n += 1
            if limit and n >= limit:
                return
            buf = []
        cur_key = key
        buf.append(r)
    if buf:
        yield flush(cur_key[0], cur_key[1], buf)


# --------------------------------------------------------------------------------------------
# Go-Browse raw (apurvaga/go-browse-wa-raw): one row per step, success labels, three generator models
# --------------------------------------------------------------------------------------------

def _gb_raw_rows() -> Iterator[dict]:
    """Yields nested dicts shaped like the original json column (graph_data/node_data/step_data/traj_data)."""
    for p in sorted(RAW.glob("gobrowse/go-browse-wa-raw/*.parquet")):
        for r in iter_parquet_rows([p], batch_size=32):
            yield r["json"] if "json" in r else r
    if not any(RAW.glob("gobrowse/go-browse-wa-raw/*.parquet")):
        yield from iter_jsonl(sorted(RAW.glob("adp_rawhead/go-browse-wa.head.jsonl")))


def _gb_raw_traj(rows: list[dict]) -> dict:
    t0 = rows[0]
    td, gd = t0.get("traj_data") or {}, t0.get("graph_data") or {}
    steps = []
    for r in rows:
        sd = r.get("step_data") or {}
        obs = (sd.get("obs") or {}).get("axtree_txt")
        raw = sd.get("parsed_action")
        steps.append(_step(url_from_axtree(obs), obs, "axtree", parse_call_action(raw), raw, sd.get("thought")))
    ev = ((td.get("misc") or {}).get("evaluation_info") or {})
    model = (((t0.get("step_data") or {}).get("misc") or {}).get("agent_config") or {}).get("model_id")
    site = GOBROWSE_DOMAIN_TO_SITE.get(gd.get("domain"), gd.get("domain"))
    node_url = (t0.get("node_data") or {}).get("node_url")
    digest = hashlib.md5(json.dumps([node_url, td.get("goal")]).encode()).hexdigest()[:10]
    tid = f"go-browse-wa-raw:{t0.get('__key__', '')}:{gd.get('domain')}:{td.get('traj_num')}:{digest}"
    return _traj("go-browse-wa-raw", tid, td.get("goal"), steps, LIC_MIT, site=site, success=td.get("success"),
                 meta={"model_id": model, "judge_status": (ev.get("output") or {}).get("status"),
                       "reward": td.get("reward"), "node_url": node_url, "response": td.get("response")})


def load_gobrowse_raw(limit: int | None = None) -> Iterator[dict]:
    n, buf, key = 0, [], None
    for r in _gb_raw_rows():
        td, sd = r.get("traj_data") or {}, r.get("step_data") or {}
        k = ((r.get("node_data") or {}).get("node_url"), td.get("goal"), td.get("traj_num"))
        if buf and (k != key or sd.get("step_number") == 0):
            yield _gb_raw_traj(buf)
            n += 1
            if limit and n >= limit:
                return
            buf = []
        key = k
        buf.append(r)
    if buf:
        yield _gb_raw_traj(buf)


# --------------------------------------------------------------------------------------------
# Go-Browse processed (apurvaga/go-browse-wa): one row per step, prompt/completion, traj_reward
# --------------------------------------------------------------------------------------------

def _section(text: str, header: str) -> str | None:
    m = re.search(rf"^# {re.escape(header)}\n(.*?)(?=^# [A-Z]|\Z)", text, re.S | re.M)
    return m.group(1).strip("\n") if m else None


def _gb_completion(c: str) -> tuple[str | None, str | None]:
    s = (c or "").strip()
    m = re.search(r"\{.*\}", s, re.S)
    if m:
        try:
            d = json.loads(m.group(0))
            return d.get("action"), d.get("thought")
        except json.JSONDecodeError:
            pass
    a = re.search(r'"action"\s*:\s*"(.*?)"\s*\}', s, re.S)
    t = re.search(r'"thought"\s*:\s*"(.*?)",\s*"action"', s, re.S)
    return (a.group(1) if a else None), (t.group(1) if t else None)


def load_gobrowse(limit: int | None = None) -> Iterator[dict]:
    paths = sorted(RAW.glob("gobrowse/go-browse-wa/data/*.parquet"))
    n, buf = 0, []

    def flush(rows):
        steps, goal = [], None
        for r in rows:
            sd = r["step_data"]
            user = next((m["content"] for m in sd["prompt"] if m["role"] == "user"), "")
            goal = goal or _section(user, "Goal")
            obs = _section(user, "Current page Accessibility Tree")
            raw, thought = _gb_completion(sd["completion"][0]["content"] if sd["completion"] else "")
            steps.append(_step(url_from_axtree(obs), obs, "axtree", parse_call_action(raw), raw, thought))
        reward = rows[0].get("traj_reward")
        return _traj("go-browse-wa", f"go-browse-wa:{rows[0]['step_idx']}", goal, steps, LIC_MIT,
                     success=None if reward is None else reward >= 1.0,
                     meta={"traj_reward": reward, "traj_length": rows[0].get("traj_length")})

    for r in iter_parquet_rows(paths, batch_size=64):
        if buf and r.get("step_number") == 0:
            yield flush(buf)
            n += 1
            if limit and n >= limit:
                return
            buf = []
        buf.append(r)
    if buf:
        yield flush(buf)


# --------------------------------------------------------------------------------------------
# Synatra raw (oottyy/Synatra == ADP synatra/full_raw.jsonl): one synthetic step per record
# --------------------------------------------------------------------------------------------

_SY_WEBSITE = re.compile(r'^website\s*=\s*"(.*?)"\s*$', re.M)
_SY_OBS = re.compile(r'observation\s*=\s*"""(.*?)"""', re.S)
_SY_OBJ = re.compile(r'^objective\s*=\s*"(.*)"\s*$', re.M)
_SY_CALL = re.compile(r"^\s*([a-z_]+\(.*\))\s*$")


def _sy_call(line: str) -> dict:
    c = _call(line)
    return normalize_call(*c) if c else act("invalid", raw=line)


def load_synatra(limit: int | None = None) -> Iterator[dict]:
    """Past actions (from `def solve():`) become steps without observations; the last step has the
    synthetic accessibility tree and the target action. Element ids in past actions are not grounded."""
    paths = _first_existing("synatra/synatra/full_raw.jsonl", "synatra/*.jsonl", "adp_rawhead/synatra.head.jsonl")
    n = 0
    for i, rec in enumerate(iter_jsonl(paths)):
        prompt, resp = rec.get("prompt") or "", rec.get("response") or ""
        web = _SY_WEBSITE.search(prompt)
        obs = _SY_OBS.search(prompt)
        obj = _SY_OBJ.search(prompt)
        steps, comment = [], []
        body = prompt.split("def solve():", 1)[1] if "def solve():" in prompt else ""
        for line in body.splitlines():
            s = line.strip()
            if s.startswith("#"):
                comment.append(s.lstrip("# ").strip())
            elif _SY_CALL.match(s):
                steps.append(_step(None, None, None, _sy_call(s), s, "\n".join(comment) or None))
                comment = []
        r_lines = resp.strip().splitlines()
        call_idx = next((j for j in range(len(r_lines) - 1, -1, -1) if _SY_CALL.match(r_lines[j].strip())), None)
        raw = r_lines[call_idx].strip() if call_idx is not None else None
        thought = "\n".join(ln for j, ln in enumerate(r_lines) if j != call_idx).strip()
        steps.append(_step(None, obs.group(1) if obs else None, "axtree",
                           _sy_call(raw) if raw else act("invalid", raw=resp[-200:]), raw, thought))
        website = (web.group(1) if web else "") or None
        yield _traj("synatra", f"synatra:{i}", obj.group(1) if obj else None, steps, LIC_CC_BY_SA,
                    site=website, meta={"synthetic_page": True, "n_history_steps": len(steps) - 1})
        n += 1
        if limit and n >= limit:
            return


# --------------------------------------------------------------------------------------------
# Registry
# --------------------------------------------------------------------------------------------

SOURCES: dict[str, tuple[Callable[..., Iterator[dict]], str]] = {
    "mind2web": (load_mind2web, "osunlp/Mind2Web original JSON (raw/mind2web/data/train/*.json, raw/mind2web/test/**)"),
    "nnetnav-live": (lambda limit=None: load_nnetnav("live", limit), "stanfordnlp/nnetnav-live (raw/nnetnav/live/default/{train,test}/*.parquet)"),
    "nnetnav-wa": (lambda limit=None: load_nnetnav("wa", limit), "stanfordnlp/nnetnav-wa (raw/nnetnav/wa/default/{train,test}/*.parquet)"),
    "go-browse-wa": (load_gobrowse, "apurvaga/go-browse-wa processed steps (raw/gobrowse/go-browse-wa/data/*.parquet)"),
    "go-browse-wa-raw": (load_gobrowse_raw, "apurvaga/go-browse-wa-raw json column, image-free shard sample (raw/gobrowse/go-browse-wa-raw/*.parquet)"),
    "synatra": (load_synatra, "oottyy/Synatra == ADP synatra/full_raw.jsonl (raw/synatra/synatra/full_raw.jsonl)"),
    "adp/mind2web": (lambda limit=None: load_adp("mind2web", limit), "ADP std (raw/adp/mind2web/full_std.jsonl)"),
    "adp/nnetnav-live": (lambda limit=None: load_adp("nnetnav-live", limit), "ADP std (raw/adp/nnetnav-live/full_std.jsonl)"),
    "adp/nnetnav-wa": (lambda limit=None: load_adp("nnetnav-wa", limit), "ADP std (raw/adp/nnetnav-wa/full_std.jsonl)"),
    "adp/go-browse-wa": (lambda limit=None: load_adp("go-browse-wa", limit), "ADP std (raw/adp/go-browse-wa/full_std.jsonl)"),
    "adp/synatra": (lambda limit=None: load_adp("synatra", limit), "ADP std (raw/adp/synatra/full_std.jsonl)"),
}


def iter_source(name: str, limit: int | None = None) -> Iterator[dict]:
    fn, _ = SOURCES[name]
    return fn(limit=limit)
