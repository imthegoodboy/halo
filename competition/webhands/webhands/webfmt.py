"""Canonical format for the general web agent (capability phase): BrowserGym-compatible actions as tool calls.

User message:
    GOAL: <task>

    HISTORY:
    Step 1: <earlier brief reasoning>
    Action: click('146')
    ...            (or "No steps yet.")

    PAGE:
    URL: <url>
    <BrowserGym-style accessibility tree, ids in square brackets>

Assistant: content = brief reasoning (rendered as the gpt-oss analysis channel), tool_calls = [one call].
The system prompt and tool descriptions come from the generated pack `system_web` (never hand-written text).
"""

from __future__ import annotations

import ast
import json
import re

from webhands import content

ACTIONS = ("click", "hover", "fill", "clear", "select_option", "press", "scroll", "go_back", "go_forward", "goto",
           "new_tab", "tab_focus", "tab_close", "send_msg_to_user", "report_infeasible")
ARG_ORDER = {"click": ["bid"], "hover": ["bid"], "fill": ["bid", "value"], "clear": ["bid"],
             "select_option": ["bid", "options"], "press": ["bid", "key_comb"], "scroll": ["delta_x", "delta_y"],
             "go_back": [], "go_forward": [], "goto": ["url"], "new_tab": [], "tab_focus": ["index"], "tab_close": [],
             "send_msg_to_user": ["text"], "report_infeasible": ["reason"]}


def system_prompt() -> str:
    return content.data("system_web")["system_prompt"]


def tool_schemas() -> list[dict]:
    from webhands.content_spec import WEB_TOOLS_SPEC
    gen = content.data("system_web")["tools"]
    out = []
    for name, spec in WEB_TOOLS_SPEC.items():
        props = {p: {"type": t[0], "description": gen[name]["params"][p]} for p, t in spec["params"].items()}
        out.append({"type": "function", "function": {"name": name, "description": gen[name]["description"],
                                                     "parameters": {"type": "object", "properties": props,
                                                                    "required": list(spec["params"])}}})
    return out


# ----------------------------------------------------------------------------- actions

_CALL = re.compile(r"^\s*([a-z_]+)\((.*)\)\s*$", re.S)


def parse_action_str(s: str) -> dict | None:
    """BrowserGym action string -> {"name", "args"} (canonical arg names). None if not parseable."""
    m = _CALL.match(s or "")
    if not m:
        return None
    name, inner = m.group(1), m.group(2).strip()
    if name == "dblclick":
        name = "click"
    if name not in ARG_ORDER:
        return None
    try:
        vals = list(ast.literal_eval(f"[{inner}]")) if inner else []  # literals only (untrusted data)
    except Exception:
        return None
    if name == "select_option" and vals and isinstance(vals[-1], list):
        vals[-1] = vals[-1][0] if len(vals[-1]) == 1 else ", ".join(map(str, vals[-1]))
    keys = ARG_ORDER[name]
    if len(vals) < len(keys):
        if name == "press" and len(vals) == 1:      # press(key) without a target element
            return {"name": "press", "args": {"bid": "", "key_comb": str(vals[0])}}
        return None
    args = {}
    for k, v in zip(keys, vals):
        if k in ("delta_x", "delta_y"):
            args[k] = float(v)
        elif k == "index":
            args[k] = int(v)
        else:
            args[k] = str(v)
    return {"name": name, "args": args}


def _q(v) -> str:
    if isinstance(v, (int, float)):
        return str(int(v)) if float(v).is_integer() else str(v)
    return "'" + str(v).replace("\\", "\\\\").replace("'", "\\'") + "'"


def action_str(name: str, args: dict) -> str:
    return f"{name}(" + ", ".join(_q(args[k]) for k in ARG_ORDER.get(name, list(args)) if k in args) + ")"


def tool_call(name: str, args: dict, k: int = 0) -> dict:
    ordered = {key: args[key] for key in ARG_ORDER.get(name, list(args)) if key in args}
    return {"id": f"call_{k}", "type": "function",
            "function": {"name": name, "arguments": json.dumps(ordered, ensure_ascii=False)}}


# ----------------------------------------------------------------------------- observation

def clean_goal(goal: str) -> str:
    """Same goal cleaning for training rows and eval: list numbers, 'Task N:' prefixes, stray dashes and quotes."""
    g = re.sub(r"\s+", " ", (goal or "")).strip()
    g = re.sub(r"^\s*\d+[.)]\s+", "", g)
    g = re.sub(r"^\s*(?:-\s*)?(?:Task\s*\d+\s*[:.)-]\s*)?", "", g)
    g = g.replace('""', '"').strip()
    if len(g) >= 2 and g[0] in "\"'“" and g[-1] in "\"'”":
        g = g[1:-1].strip()
    if g.count('"') % 2:
        g = g.strip('"').strip()
    return g


def render_history(history: list[dict]) -> str:
    """Same history format for training rows and eval: steps without a thought are one line; uninformative events
    (noop, waits, focus) are dropped and the steps renumbered."""
    from webhands.pageclean import tidy_event
    lines, n = [], 0
    for h in history or []:
        if h.get("action"):
            act = f"Action: {h['action']}"
        else:
            ev = tidy_event(str(h.get("note") or ""))
            if ev is None:
                continue
            act = f"Event: {ev}"
        n += 1
        lines.append(f"Step {n}: {h['thought']}\n{act}" if h.get("thought") else f"Step {n}: {act}")
    return "\n".join(lines) if lines else "No steps yet."


def render_user(goal: str, history: list[dict], url: str | None, axtree: str, tabs: list[str] | None = None) -> str:
    from webhands.pageclean import clean_page, hide_secrets
    page = [f"URL: {hide_secrets(url) if url else 'unknown'}"]
    if tabs and len(tabs) > 1:
        page.append("TABS: " + " | ".join(f"[{i}] {t}" for i, t in enumerate(tabs)))
    page.append(clean_page(axtree.rstrip())[0])
    return f"GOAL: {clean_goal(goal)}\n\nHISTORY:\n{render_history(history)}\n\nPAGE:\n" + "\n".join(page)


def element_line(axtree: str, bid: str) -> str | None:
    """The tree line for element [bid], stripped (used to describe the target to the teacher)."""
    m = re.search(rf"^\s*\[{re.escape(str(bid))}\][^\n]*", axtree, re.M)
    return m.group(0).strip() if m else None


def element_name(axtree: str, bid: str) -> str:
    line = element_line(axtree, bid) or ""
    m = re.search(r"\]\s+\S+\s+'((?:[^'\\]|\\.)*)'", line)
    return m.group(1) if m else ""


def row(system: str, tools: list[dict], user: str, thought: str, name: str, args: dict, meta: dict) -> dict:
    msgs = [{"role": "system", "content": system}, {"role": "user", "content": user},
            {"role": "assistant", "content": thought, "tool_calls": [tool_call(name, args)]}]
    return {"messages": json.dumps(msgs, ensure_ascii=False), "tools": json.dumps(tools, ensure_ascii=False),
            "reasoning_effort": "low", **meta}
