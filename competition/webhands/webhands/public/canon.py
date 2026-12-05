"""Canonical page text + action format shared by every public source (and by the eval harness).

Page text = BrowserGym flatten_axtree_to_str style, normalized:
  [bid] role 'name', prop=value, flag
  StaticText 'text'
One node per line, tab-indented by depth. normalize_axtree() drops empty text, hoists unnamed layout
containers / icons, rewrites self-hosted hosts, shortens URLs and strips escape junk. Run it on every
source AND on live BrowserGym observations at eval time, so training and eval look the same.

Actions = BrowserGym high-level names with the exact argument names of WEB_TOOLS_SPEC.
"""

from __future__ import annotations

import re

_ZERO_WIDTH = re.compile("[​‌‍‎‏‪-‮⁠-⁤﻿]")
_LIT_ESC = re.compile(r"\\x[0-9a-fA-F]{2}|\\u[0-9a-fA-F]{4}|\\u200[bcdef]|\\ufeff")
_DATA_URI = re.compile(r"data:[a-zA-Z0-9.+/-]+;base64,[A-Za-z0-9+/=]{16,}")
_WS = re.compile(r"\s+")

ICON_ROLES = {"image", "img", "graphics-symbol", "graphics-document", "graphics-object", "svg"}
HIDE_UNNAMED = {"generic", "none", "presentation", "list", "listitem", "cell", "gridcell", "row", "rowgroup",
                "LabelText", "group", "paragraph", "Section", "section", "image", "img", "figure", "article",
                "DescriptionList", "term", "definition", "strong", "emphasis", "time", "superscript", "subscript",
                "blockquote", "Abbr", "abbr", "insertion", "deletion", "mark", "code", "ruby"}


def clean_text(s: str | None, cap: int | None = None) -> str:
    """Collapse whitespace, drop zero-width/bidi chars, literal escape junk and base64 data URIs."""
    if not s:
        return ""
    s = s.replace("\xa0", " ")
    s = _LIT_ESC.sub(" ", s)
    s = _ZERO_WIDTH.sub("", s)
    s = _DATA_URI.sub("data:…", s)
    s = _WS.sub(" ", s).strip()
    if cap and len(s) > cap:
        s = s[: cap - 1].rstrip() + "…"
    return s


def q(s: str) -> str:
    """Quote like BrowserGym: single quotes, inner single quotes backslash-escaped."""
    return "'" + s.replace("\\", "\\\\").replace("'", "\\'") + "'"


def node_line(depth: int, role: str, name: str = "", bid: str | None = None, props: list[str] | None = None) -> str:
    head = f"[{bid}] {role} {q(name)}" if bid is not None else f"{role} {q(name)}"
    if props:
        head += ", " + ", ".join(props)
    return "\t" * depth + head


def has_bid(text: str, bid: str) -> bool:
    return re.search(rf"(^|\s)\[{re.escape(str(bid))}\] ", text or "", re.M) is not None


def short_url(u: str, cap: int = 80) -> str:
    u = clean_text(u)
    return u if len(u) <= cap else u[: cap - 1] + "…"


# ----------------------------------------------------------------------------- AXTree normalization

# BrowserGym writes names with repr(): a name containing an apostrophe comes in double quotes
_LINE = re.compile(r"""^(\t*)(?:\[([^\]]+)\] )?([A-Za-z][A-Za-z-]*)(?: (?:'((?:[^'\\]|\\.)*)'|"((?:[^"\\]|\\.)*)"))?(.*)$""")
_URL_PROP = re.compile(r"url='((?:[^'\\]|\\.)*)'")


def rewrite_hosts(text: str, host_map: dict[str, str] | None) -> str:
    if not host_map:
        return text
    for src, dst in host_map.items():
        text = text.replace(src, dst)
    return text


def normalize_axtree(text: str, host_map: dict[str, str] | None = None, url_cap: int = 80) -> str:
    """Normalize BrowserGym-style AXTree text (see module doc). Unparseable lines are kept, cleaned."""
    if not text:
        return ""
    text = rewrite_hosts(text, host_map)
    out: list[str] = []
    hidden: list[int] = []             # depths of hidden ancestors (stack)
    for raw in text.split("\n"):
        if not raw.strip():
            continue
        m = _LINE.match(raw)
        if not m:
            out.append(clean_text(raw))
            continue
        tabs, bid, role, name_sq, name_dq, rest = m.groups()
        name = name_sq if name_sq is not None else (name_dq.replace('\\"', '"') if name_dq is not None else None)
        depth = len(tabs)
        while hidden and hidden[-1] >= depth:
            hidden.pop()
        name = clean_text((name or "").replace("\\'", "'"), 200)
        rest = rest or ""
        rest = _URL_PROP.sub(lambda mm: "url=" + q(short_url(mm.group(1).replace("\\'", "'"), url_cap)), rest)
        rest = clean_text(rest)
        if role == "StaticText" and not name:
            continue
        props = rest.lstrip(", ").strip()
        if role in ICON_ROLES and not name:
            if not bid:                  # decorative image without an id: nothing to act on
                hidden.append(depth)
                continue
            # an unnamed icon WITH an id is kept: it may be the only handle for a click (star, trash, menu...)
        elif role in HIDE_UNNAMED and not name and not props:
            hidden.append(depth)
            continue
        new_depth = max(0, depth - len(hidden))
        line = node_line(new_depth, role, name, bid)
        if props:
            line += ", " + props
        out.append(line)
    return "\n".join(_dedupe_static(out))


def _dedupe_static(lines: list[str]) -> list[str]:
    out, prev = [], None
    for ln in lines:
        s = ln.strip()
        if s.startswith("StaticText ") and s == prev:
            continue
        out.append(ln)
        prev = s
    return out


# ----------------------------------------------------------------------------- actions

def canon_action(a: dict | None) -> dict | None:
    """Loader-normalized action -> exact BrowserGym tool call {name, args}. None = drop the step
    (approximate, lenient, multi-call, keyboard-only, non-left click, or unknown)."""
    if not a:
        return None
    n, g = a.get("name"), dict(a.get("args") or {})
    if g.get("lenient") or g.get("approx_from") or (g.get("n_calls") or 1) > 1:
        return None
    bid = g.get("bid")
    if n == "click":
        if not bid or g.get("button") not in (None, "left"):
            return None
        return {"name": "click", "args": {"bid": str(bid)}}
    if n == "fill":
        if not bid or g.get("value") is None or g.get("press_enter_after"):
            return None
        return {"name": "fill", "args": {"bid": str(bid), "value": str(g["value"])}}
    if n == "select_option":
        opt = g.get("options")
        if isinstance(opt, (list, tuple)):
            if len(opt) != 1:
                return None
            opt = opt[0]
        if not bid or not opt:
            return None
        return {"name": "select_option", "args": {"bid": str(bid), "options": str(opt)}}
    if n == "hover":
        return {"name": "hover", "args": {"bid": str(bid)}} if bid else None
    if n == "press":
        key = g.get("key") or g.get("key_comb")
        if not bid or not key:
            return None
        return {"name": "press", "args": {"bid": str(bid), "key_comb": str(key)}}
    if n == "scroll":
        try:
            return {"name": "scroll", "args": {"delta_x": float(g.get("dx", g.get("delta_x", 0)) or 0),
                                               "delta_y": float(g.get("dy", g.get("delta_y", 0)) or 0)}}
        except (TypeError, ValueError):
            return None
    if n in ("go_back", "go_forward", "tab_close"):
        return {"name": n, "args": {}}
    if n == "new_tab":
        return {"name": "new_tab", "args": {}} if not g.get("url") else None
    if n == "goto":
        return {"name": "goto", "args": {"url": str(g["url"])}} if g.get("url") else None
    if n == "tab_focus":
        return {"name": "tab_focus", "args": {"index": int(g["index"])}} if g.get("index") is not None else None
    if n == "send_msg_to_user":
        t = str(g.get("text") or "").strip()
        return {"name": "send_msg_to_user", "args": {"text": t}} if t else None
    if n == "report_infeasible":
        return {"name": "report_infeasible", "args": {"reason": str(g.get("reason") or "").strip()}}
    if n == "noop":
        return {"name": "noop", "args": {}}
    return None


EDITABLE = {"textbox", "searchbox", "combobox", "spinbutton"}
SELECTABLE = {"combobox", "listbox"}


def target_role(text: str, bid: str) -> str | None:
    """Role of the element [bid] in canonical page text (None if absent)."""
    m = re.search(rf"(?:^|\s)\[{re.escape(str(bid))}\] ([A-Za-z]+) ", text or "", re.M)
    return m.group(1) if m else None


def role_ok(action: dict, text: str) -> bool:
    """fill must target an editable field, select_option a dropdown/list box."""
    bid = action.get("args", {}).get("bid")
    if bid is None:
        return True
    r = target_role(text, bid)
    if action["name"] == "fill":
        return r in EDITABLE
    if action["name"] == "select_option":
        return r in SELECTABLE
    return r is not None
