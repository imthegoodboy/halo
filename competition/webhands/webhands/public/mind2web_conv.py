"""Mind2Web train (osunlp/Mind2Web, CC BY 4.0) -> canonical AXTree-style text + BrowserGym actions.

Mind2Web ships only cleaned HTML (tags with backend_node_id, aria_label, alt, input_value, option_selected,
role, type, value, name). We map tags to accessibility roles and render BrowserGym-style lines with
bid = backend_node_id. Pruning is label-independent: the same rules run whatever the target element is.
Never reads the test splits.
"""

from __future__ import annotations

import collections
import json
import statistics
from html.parser import HTMLParser
from pathlib import Path
from typing import Iterator

from webhands.public.canon import clean_text, has_bid, node_line, normalize_axtree, q as quote, role_ok
from webhands.public.loaders import RAW, _iter_json_array

LICENSE = "CC-BY-4.0"
BUDGET = 16_000          # max chars of page text after pruning (~5k tokens)
HIDE_UNNAMED = {"listitem", "cell", "gridcell", "columnheader", "LabelText", "image"}
TEXT_CAP = 120           # max chars per StaticText line
NAME_CAP = 100
TEXTBOX_TYPES = {"", "text", "search", "email", "password", "number", "tel", "url", "date", "datetime-local",
                 "month", "week", "time"}
LANDMARKS = {"header": "banner", "footer": "contentinfo", "nav": "navigation", "main": "main", "form": "form",
             "dialog": "dialog", "table": "table"}
ROLE_ATTR = {"button": "button", "link": "link", "checkbox": "checkbox", "radio": "radio", "tab": "tab",
             "menuitem": "menuitem", "option": "option", "combobox": "combobox", "textbox": "textbox",
             "searchbox": "searchbox", "switch": "switch", "slider": "slider", "heading": "heading",
             "dialog": "dialog", "navigation": "navigation", "banner": "banner", "main": "main",
             "listbox": "listbox", "img": "image", "image": "image", "spinbutton": "spinbutton"}
INTERACTIVE = {"link", "button", "textbox", "searchbox", "checkbox", "radio", "combobox", "listbox", "option",
               "tab", "menuitem", "switch", "slider", "spinbutton"}
TEXT_NAMED = {"link", "button", "option", "tab", "menuitem", "heading", "checkbox", "radio", "switch", "LabelText",
              "listitem", "cell", "gridcell", "columnheader"}
LEAF_ONLY = {"listitem", "cell", "gridcell", "columnheader", "LabelText"}   # text-named only when leaf-like


class Node:
    __slots__ = ("tag", "attrs", "children", "text")

    def __init__(self, tag, attrs):
        self.tag, self.attrs, self.children, self.text = tag, attrs, [], ""


class _Parser(HTMLParser):
    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.root = Node("#root", {})
        self.stack = [self.root]

    def handle_starttag(self, tag, attrs):
        n = Node(tag, dict(attrs))
        self.stack[-1].children.append(n)
        self.stack.append(n)

    def handle_startendtag(self, tag, attrs):
        self.stack[-1].children.append(Node(tag, dict(attrs)))

    def handle_endtag(self, tag):
        for i in range(len(self.stack) - 1, 0, -1):
            if self.stack[i].tag == tag:
                del self.stack[i:]
                return

    def handle_data(self, data):
        if data.strip():
            self.stack[-1].text += data


def parse(html: str) -> Node:
    p = _Parser()
    p.feed(html or "")
    p.close()
    return p.root


def all_text(n: Node) -> str:
    parts = [n.text] if n.text else []
    for c in n.children:
        t = all_text(c)
        if t:
            parts.append(t)
    return " ".join(parts)


def role_of(n: Node) -> str | None:
    a, t = n.attrs, n.tag
    r = (a.get("role") or "").strip().lower()
    if r in ROLE_ATTR:
        return ROLE_ATTR[r]
    if t == "a":
        return "link"
    if t == "button":
        return "button"
    if t == "input":
        typ = (a.get("type") or "").lower()
        if typ in ("checkbox", "radio"):
            return typ
        if typ in ("submit", "button", "reset", "image"):
            return "button"
        if typ == "hidden":
            return None
        return "textbox" if typ in TEXTBOX_TYPES else "textbox"
    if t == "textarea":
        return "textbox"
    if t == "select":
        return "combobox"
    if t == "option":
        return "option"
    if t == "img":
        return "image" if (a.get("alt") or a.get("aria_label")) else None
    if t in ("h1", "h2", "h3", "h4", "h5", "h6"):
        return "heading"
    if t in LANDMARKS:
        return LANDMARKS[t]
    if t == "label":
        return "LabelText"
    if t == "li":
        return "listitem"
    if t in ("td",):
        return "gridcell" if (a.get("role") or "") == "gridcell" else "cell"
    if t == "th":
        return "columnheader"
    if t == "svg":
        return "image"
    if t == "text":
        return "StaticText"
    return None


def render(root: Node) -> str:
    """Render the tree; returns BrowserGym-style text (unpruned except per-line caps)."""
    lines: list[str] = []

    def walk(n: Node, depth: int) -> None:
        role = role_of(n)
        a = n.attrs
        bid = a.get("backend_node_id")
        if role == "StaticText":
            t = clean_text(n.text, TEXT_CAP)
            if t:
                lines.append(node_line(depth, "StaticText", t))
            for c in n.children:
                walk(c, depth)
            return
        if role is None:                       # layout node: hoist children
            if n.text.strip():
                t = clean_text(n.text, TEXT_CAP)
                if t:
                    lines.append(node_line(depth, "StaticText", t))
            for c in n.children:
                walk(c, depth)
            return
        name = clean_text(a.get("aria_label") or "", NAME_CAP)
        props: list[str] = []
        consumed_text = False
        if not name and role == "image":
            name = clean_text(a.get("alt"), NAME_CAP)
        if not name and role in TEXT_NAMED and not (role in LEAF_ONLY and _has_interactive_kids(n)):
            name = clean_text(all_text(n), NAME_CAP)
            consumed_text = bool(name)
        if not name and role in ("textbox", "combobox", "searchbox"):
            name = clean_text(a.get("name") or a.get("alt") or "", NAME_CAP)
        if role in ("textbox", "searchbox"):
            v = clean_text(a.get("input_value") or a.get("value") or "", 80)
            if v:
                props.append("value=" + quote(v))
        if role == "combobox":
            sel = [c for c in n.children if c.tag == "option" and c.attrs.get("option_selected") in ("true", "True", "1")]
            if sel:
                props.append("value=" + quote(clean_text(all_text(sel[0]), 60)))
        if role == "option" and a.get("option_selected") in ("true", "True", "1"):
            props.append("selected")
        if not name and not props and role in HIDE_UNNAMED:     # unnamed container / icon: hoist children
            for c in n.children:
                walk(c, depth)
            return
        lines.append(node_line(depth, role, name, bid, props))
        for c in n.children:
            if consumed_text and role_of(c) in (None, "StaticText") and not _has_interactive(c):
                continue                       # text already used as the name
            walk(c, depth + 1)

    for c in root.children:
        walk(c, 0)
    return "\n".join(_dedupe_text(lines))


def _has_interactive_kids(n: Node) -> bool:
    return any(_has_interactive(c) for c in n.children)


def _has_interactive(n: Node) -> bool:
    r = role_of(n)
    if r in INTERACTIVE or r == "image":
        return True
    return any(_has_interactive(c) for c in n.children)


def _dedupe_text(lines: list[str]) -> list[str]:
    out, prev = [], None
    for ln in lines:
        s = ln.strip()
        if s.startswith("StaticText ") and s == prev:
            continue
        out.append(ln)
        prev = s
    return out


_KEEP_ROLES = INTERACTIVE | {"heading", "image", "LabelText", "banner", "main", "navigation", "contentinfo", "form",
                             "dialog", "table", "listitem", "cell", "gridcell", "columnheader"}


def _role(line: str) -> str:
    s = line.lstrip("\t")
    if s.startswith("["):
        s = s.split("] ", 1)[1] if "] " in s else s
    return s.split(" ", 1)[0]


def prune(text: str, budget: int = BUDGET) -> str:
    """Label-independent staged pruning (identical whatever the target is):
    1) cap StaticText at 60 chars and select options at 25 per list, keep 1 StaticText per run;
    2) keep StaticText only when it directly precedes an interactive element (field labels);
    3) truncate to the budget by line order."""
    if len(text) <= budget:
        return text
    lines = text.split("\n")
    out, run, opts = [], 0, 0
    seen_named: dict = {}
    for ln in lines:
        r = _role(ln)
        if r in ("link", "menuitem", "button"):
            body = ln.lstrip("\t").split("] ", 1)[-1]
            if body.rstrip().endswith("''"):
                continue                                   # unnamed link/button with no props
            seen_named[body] = seen_named.get(body, 0) + 1
            if seen_named[body] > 2:
                continue                                   # repeated menu entry

        if r == "StaticText":
            run += 1
            if run > 1:
                continue
            depth = len(ln) - len(ln.lstrip("\t"))
            body = ln.lstrip("\t")[len("StaticText "):]
            if len(body) > 62:
                body = body[:58].rstrip() + "…'"
            out.append("\t" * depth + "StaticText " + body)
            continue
        run = 0
        if r == "option":
            opts += 1
            if opts > 15 and ", selected" not in ln:
                continue
        else:
            opts = 0
        out.append(ln)
    text2 = "\n".join(out)
    if len(text2) <= budget:
        return text2
    keep = []
    for i, ln in enumerate(out):
        if _role(ln) == "StaticText":
            nxt = out[i + 1] if i + 1 < len(out) else ""
            if _role(nxt) not in INTERACTIVE:
                continue
        keep.append(ln)
    text3 = "\n".join(keep)
    if len(text3) <= budget:
        return text3
    res, total = [], 0
    for ln in keep:
        if total + len(ln) + 1 > budget:
            break
        res.append(ln)
        total += len(ln) + 1
    return "\n".join(res)


OPS = {"CLICK": "click", "TYPE": "fill", "SELECT": "select_option", "HOVER": "hover", "ENTER": "press"}


def to_action(op: dict, bid: str) -> dict:
    orig = (op.get("original_op") or op.get("op") or "").upper()
    v = op.get("value") or ""
    kind = OPS.get(orig)
    if kind == "click":
        return {"name": "click", "args": {"bid": bid}}
    if kind == "fill":
        return {"name": "fill", "args": {"bid": bid, "value": v}}
    if kind == "select_option":
        return {"name": "select_option", "args": {"bid": bid, "options": v}}
    if kind == "hover":
        return {"name": "hover", "args": {"bid": bid}}
    if kind == "press":
        return {"name": "press", "args": {"bid": bid, "key_comb": "Enter"}}
    return {"name": "invalid", "args": {}}


def train_files() -> list[Path]:
    return sorted((RAW / "mind2web" / "data" / "train").glob("train_*.json"))


def convert(stats: dict | None = None) -> Iterator[dict]:
    stats = stats if stats is not None else {}
    drops = stats.setdefault("drops", collections.Counter())
    before, after = stats.setdefault("len_before", []), stats.setdefault("len_after", [])
    for path in train_files():
        for task in _iter_json_array(path):
            steps = []
            all_actions = []
            reprs = task.get("action_reprs") or []
            n_actions = len(task.get("actions") or [])
            for i, a in enumerate(task.get("actions") or []):
                _op = a.get("operation") or {}
                _op = json.loads(_op) if isinstance(_op, str) else _op
                _pos = [json.loads(p) if isinstance(p, str) else p for p in (a.get("pos_candidates") or [])]
                _t = next((p for p in _pos if p.get("is_original_target")), _pos[0] if _pos else None)
                all_actions.append({"orig_step": i, "repr": reprs[i] if i < len(reprs) else None,
                                    "action": to_action(_op, str(_t["backend_node_id"])) if _t else None})
                op = a.get("operation") or {}
                if isinstance(op, str):
                    op = json.loads(op)
                pos = [json.loads(p) if isinstance(p, str) else p for p in (a.get("pos_candidates") or [])]
                target = next((p for p in pos if p.get("is_original_target")), pos[0] if pos else None)
                if not target:
                    drops["no_target_label"] += 1
                    continue
                bid = str(target["backend_node_id"])
                html = a.get("cleaned_html") or ""
                full = normalize_axtree(render(parse(html)))
                before.append(len(full))
                if not has_bid(full, bid):
                    drops["target_not_rendered"] += 1
                    continue
                pruned = prune(full)
                if not has_bid(pruned, bid):
                    drops["target_pruned_by_budget"] += 1
                    continue
                action = to_action(op, bid)
                if action["name"] == "invalid":
                    drops["unknown_op"] += 1
                    continue
                if action["name"] in ("fill", "select_option") and not (action["args"].get("value") or
                                                                       action["args"].get("options")):
                    drops["empty_value"] += 1
                    continue
                if not role_ok(action, pruned):
                    drops["target_role_mismatch"] += 1
                    continue
                if action["name"] == "select_option" and action["args"]["options"].strip().lower() not in pruned.lower():
                    drops["option_not_visible"] += 1
                    continue
                after.append(len(pruned))
                raw = json.dumps({"op": op, "target": bid, "repr": reprs[i] if i < len(reprs) else None},
                                 ensure_ascii=False)
                steps.append({"url": None, "obs_text": pruned, "obs_kind": "axtree", "action": action,
                              "raw_action": raw, "thought": None, "orig_step": i})
            stats["steps_total"] = stats.get("steps_total", 0) + n_actions
            stats["steps_kept"] = stats.get("steps_kept", 0) + len(steps)
            stats["trajs"] = stats.get("trajs", 0) + 1
            complete = len(steps) == n_actions and n_actions > 0
            stats["complete"] = stats.get("complete", 0) + int(complete)
            if not steps:
                continue
            yield {"source": "mind2web", "traj_id": f"mind2web:{task.get('annotation_id')}",
                   "site": task.get("website"), "domain": task.get("domain"), "goal": task.get("confirmed_task"),
                   "success": True, "license": LICENSE, "steps": steps,
                   "meta": {"split": "train", "subdomain": task.get("subdomain"), "human_demo": True,
                            "ends_without_answer": True, "complete": complete, "n_actions": n_actions,
                            "all_actions": all_actions}}


def summarize(stats: dict) -> str:
    def q(xs):
        if not xs:
            return "n/a"
        xs = sorted(xs)
        return f"median {statistics.median(xs):,.0f} / p90 {xs[int(len(xs) * 0.9)]:,} / max {xs[-1]:,}"
    return (f"mind2web: trajectories {stats.get('trajs', 0)} (complete {stats.get('complete', 0)}), steps kept "
            f"{stats.get('steps_kept', 0)}/{stats.get('steps_total', 0)}, drops {dict(stats.get('drops', {}))}\n"
            f"  chars before pruning: {q(stats.get('len_before'))}\n  chars after pruning:  {q(stats.get('len_after'))}")
