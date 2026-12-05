"""One page / history cleaner shared by training (gen/polish.py) and every eval path (webfmt.render_user), so the
model sees the same format in both.

clean_page(text, target_bid):
  - strip raw HTML tags (and tags cut off at the end of a name), unwrap ##LOC[..]##, decode HTML entities, remove
    control and zero-width characters, blank 'undefined' names;
  - hide secrets: JWTs, token-like URL parameters, CSRF / VIEWSTATE values, random-looking strings (ordinary URL
    paths and words are kept);
  - drop script / CSS / raw-HTML text lines;
  - BrowserGym conventions: StaticText lines carry no [bid]; StaticText that repeats its parent's name is dropped;
    states are written checked='true'|'false'|'mixed', pressed='true', disabled=True, selected=True|False,
    readonly=True (bare flags from other converters are rewritten).
  The target element's line is never dropped.
tidy_event(text): short, uniform history events (None = drop the step; it carries no information).
"""

from __future__ import annotations

import collections
import html
import re

import ftfy

TAG = re.compile(r"</?[a-zA-Z][a-zA-Z0-9_-]*(?:\s+[a-zA-Z_:][-\w:.]*(?:=(?:\"[^\"]*\"|'[^']*'|[^\s>]+))?)*\s*/?>")
CUT_TAG = re.compile(r"\s*</?[a-zA-Z][a-zA-Z0-9_-]*(?:\s[^>]*)?$")
TOKEN_NAME = re.compile(r"(csrf|xsrf|token|viewstate|eventvalidation|requestverification|nonce|client_id|redirect_uri|"
                        r"session_?id|bhc_|authenticity|__\w{3,})", re.I)
TOKEN_RUN = re.compile(r"[A-Za-z0-9_+=]{24,}")
JWT = re.compile(r"\beyJ[A-Za-z0-9_-]{8,}\.[A-Za-z0-9_-]{8,}(?:\.[A-Za-z0-9_-]+)?")
SECRET_PARAM = re.compile(r"([?&;#](?:[\w-]*(?:token|session|auth|secret|sig|signature|nonce|ticket|jwt|csrf)[\w-]*|"
                          r"sid|code|state|key|apikey|api_key|_gl)=)([^&#'\s\"]{12,})", re.I)
UUID = re.compile(r"\b[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}\b", re.I)
SCRIPT = re.compile(r"function\s*\(|\$\(window\)|\$\(document\)|=>\s*\{|var\s+\w+\s*=|\bif\s*\(.*\)\s*\{|"
                    r"\{[^{}]{0,80}:[^{}]{0,80};[^{}]*\}|@media|!important|\.[\w-]+\s*\{\s*[\w-]+\s*:")
# a hidden <input> rendered as a textbox: code-like name (loginURL, _udhi, vm.lookupModel.lastName) holding a value
CODE_NAME = re.compile(r"^(?=[\w.\-]*(?:[_.]|[a-z][A-Z]|\d))[A-Za-z_][\w.\-]*$")
HAS_VALUE = re.compile(r", value='(?:[^'\\]|\\.)+'")
LOC = re.compile(r"##LOC\[([^\]]*)\]##")
VALUE_PROP = re.compile(r", value='(?:[^'\\]|\\.)*'")
LINE = re.compile(r"^(\t*)(?:\[([^\]]+)\] )?([A-Za-z][A-Za-z-]*)(?: '((?:[^'\\]|\\.)*)')?(.*)$")
GARBLED = re.compile(r"^(\t*(?:\[[^\]]+\] )?[A-Za-z][A-Za-z-]*) '', \"((?:[^\"\\]|\\.)*)\"")
CTRL = re.compile(r"[\x00-\x08\x0b-\x1f\x7f​-‏  ⁠﻿]")
CHECKABLE = {"checkbox", "radio", "switch", "menuitemcheckbox", "menuitemradio"}
BARE_STATE = [(re.compile(r", checked(?=,|$)"), ", checked='true'"), (re.compile(r", pressed(?=,|$)"), ", pressed='true'"),
              (re.compile(r", disabled(?=,|$)"), ", disabled=True"), (re.compile(r", selected(?=,|$)"), ", selected=True"),
              (re.compile(r", readonly(?=,|$)"), ", readonly=True")]


def q(s: str) -> str:
    return "'" + s.replace("\\", "\\\\").replace("'", "\\'") + "'"


def _randomish(s: str) -> bool:
    """True for machine tokens (session ids, base64 keys, hex ids); False for words, CamelCase, slugs, numbers."""
    has_d = any(c.isdigit() for c in s)
    has_u = any(c.isupper() for c in s)
    has_l = any(c.islower() for c in s)
    if not has_d or not (has_u or has_l):
        return False
    cls = [0 if c.isdigit() else 1 if c.isupper() else 2 if c.islower() else 3 for c in s]
    trans = sum(a != b for a, b in zip(cls, cls[1:])) / (len(s) - 1)
    if has_u and has_l:
        return trans >= 0.4
    return len(s) >= 32 and re.fullmatch(r"[0-9a-fA-F]+", s) is not None and trans >= 0.3


def hide_secrets(line: str) -> str:
    line = JWT.sub("[hidden]", line)
    line = SECRET_PARAM.sub(lambda m: m.group(1) + "[hidden]", line)
    line = UUID.sub("[hidden]", line)
    return TOKEN_RUN.sub(lambda m: "[hidden]" if _randomish(m.group(0)) else m.group(0), line)


def _states(role: str, rest: str) -> str:
    for pat, rep in BARE_STATE:
        rest = pat.sub(rep, rest)
    if role in CHECKABLE and "checked=" not in rest:
        rest += ", checked='false'"
    if role == "option" and "selected=" not in rest:
        rest += ", selected=False"
    return rest


def clean_page(page: str, target_bid: str | None = None) -> tuple[str, collections.Counter]:
    stats = collections.Counter()
    out: list[str] = []
    parents: list[tuple[int, str]] = []          # (depth, name) of the open ancestors
    tgt = None if target_bid is None else str(target_bid)
    for raw in page.split("\n"):
        line = raw
        if CTRL.search(line):
            line = CTRL.sub("", line)
            stats["control_chars"] += 1
        if "<" in line and TAG.search(line):
            line = TAG.sub("", line)
            stats["html_tags"] += 1
        if "##LOC[" in line:
            line = LOC.sub(r"\1", line)
            stats["loc"] += 1
        g = GARBLED.match(line)
        if g:                                     # [12] link '', "Men's shoes"  ->  [12] link 'Men\'s shoes'
            name_dq = g.group(2).replace('\\"', '"')
            line = f"{g.group(1)} {q(name_dq)}" + line[g.end():]
            stats["garbled_quotes"] += 1
        m = LINE.match(line)
        if not m:
            out.append(line)
            continue
        tabs, bid, role, name, rest = m.groups()
        depth = len(tabs)
        rest = rest or ""
        is_target = tgt is not None and bid == tgt
        if role == "img":                          # BrowserGym's role name
            role = "image"
            stats["img_role"] += 1
        if role == "textbox" and name and CODE_NAME.match(name) and "placeholder=" not in rest:
            val = HAS_VALUE.search(rest)
            v = val.group(0)[9:-1] if val else ""
            if not is_target and v and (re.match(r"(https?:|/|\{|\[|\[hidden\])", v) or (" " not in v and len(v) > 20)):
                stats["hidden_input_dropped"] += 1         # machine data in a hidden <input>: not on a live page
                continue
            name = ""                                       # BrowserGym gives an unlabelled field no name
            stats["code_name_blanked"] += 1
        if name is not None:
            new = name
            if "&" in new and re.search(r"&(#\d+|#x[0-9a-fA-F]+|[a-zA-Z]+);", new):
                new = re.sub(r"(?<!\\)'", r"\\'", html.unescape(new))     # keep the name's quote escaping
                stats["html_entities"] += 1
            if new == "undefined":
                new = ""
                stats["undefined"] += 1
            elif CUT_TAG.search(new.rstrip("…").rstrip(".")):
                cut = CUT_TAG.sub("", new.rstrip("…").rstrip(".")).strip()
                if not is_target or cut:
                    new = cut
                    stats["cut_tag_name"] += 1
            name = new
        while parents and parents[-1][0] >= depth:
            parents.pop()
        if role == "StaticText" and not is_target:
            if name is not None and re.match(r"\s*<[a-zA-Z]", name):
                stats["raw_html_line_dropped"] += 1
                continue
            if name is not None and SCRIPT.search(name):
                stats["script_line_dropped"] += 1
                continue
            plain = (name or "").replace("\\'", "'").strip()
            if plain and parents and plain in parents[-1][1]:
                stats["redundant_statictext_dropped"] += 1
                continue
            if bid is not None:
                bid = None
                stats["statictext_bid_stripped"] += 1
        elif name and not is_target and SCRIPT.search(name):
            name = ""
            stats["script_name_blanked"] += 1
        if TOKEN_NAME.search(rest) or (name and TOKEN_NAME.search(name)):
            if ", value='" in rest:
                rest = VALUE_PROP.sub(", value='[hidden]'", rest)
                stats["token_value"] += 1
        new_rest = _states(role, rest)
        if new_rest != rest:
            stats["states_normalised"] += 1
            rest = new_rest
        head = f"{tabs}[{bid}] {role}" if bid is not None else f"{tabs}{role}"
        line = head + (f" '{name}'" if name is not None else "") + rest
        hidden = hide_secrets(line)
        if hidden != line:
            line = hidden
            stats["secret_hidden"] += 1
        if any(ch in line for ch in "ÃÂâ"):
            line = ftfy.fix_text(line)
        out.append(line)
        parents.append((depth, (name or "").replace("\\'", "'")))
    return "\n".join(out), stats


DROP_EVENT = re.compile(r"^(noop|waited for the page|focus\(|inspect\(|find_elements\(|send_msg_to_user|"
                        r"report_infeasible|scroll\(0, ?0\))")
M2W_EVENT = re.compile(r"^\[(\w+)\]\s*(.*?)\s*->\s*(CLICK|TYPE|SELECT|HOVER|ENTER)(?::\s*(.*))?$")


def _short(s: str, n: int = 60) -> str:
    s = re.sub(r"\s+", " ", s).strip().replace("'", "")
    return s if len(s) <= n else s[:n].rsplit(" ", 1)[0]


def tidy_event(ev: str) -> str | None:
    """Rewrite a raw history event; None = drop the step (it carries no information)."""
    ev = (ev or "").strip()
    if not ev or DROP_EVENT.match(ev):
        return None
    m = M2W_EVENT.match(ev)
    if m:
        text, op, val = _short(m.group(2)), m.group(3), _short(m.group(4) or "")
        if op == "CLICK":
            return f"click '{text}'" if text else "click (unlabelled element)"
        if op == "HOVER":
            return f"hover '{text}'" if text else "hover (unlabelled element)"
        if op == "TYPE":
            return f"typed '{val}'"
        if op == "SELECT":
            return f"selected '{val}'"
        return "pressed Enter"
    if ev.startswith("drag"):
        return "drag (list or slider)"
    if ev.count("'") % 2 or ev.count('"') % 2 or len(ev) > 110:
        return "(unrecorded action)"
    return ev
