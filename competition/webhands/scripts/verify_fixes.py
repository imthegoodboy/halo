"""Re-check the final dataset for every problem the independent audit found (each count should be 0 or tiny).

Usage: python scripts/verify_fixes.py [data/phase1/final]
"""

from __future__ import annotations

import collections
import json
import pathlib
import re
import sys

ROOT = pathlib.Path(__file__).resolve().parents[1]
CHECKS = {
    "url line wiped by [hidden]": re.compile(r"^URL: \S*\[hidden\]$", re.M),
    "[hidden] inside a URL path (not a parameter)": re.compile(r"url='[^'?]*/\[hidden\]"),
    "StaticText with a [bid]": re.compile(r"^\t*\[\w+\] StaticText ", re.M),
    "bare state flag (checked/disabled/selected)": re.compile(r", (checked|disabled|selected|pressed|readonly)(?=,|$)", re.M),
    "garbled quotes ('', \"name\")": re.compile(r" '', \""),
    "HTML entity in a name": re.compile(r"&(#\d+|#x[0-9a-fA-F]+|amp|quot|lt|gt|nbsp);"),
    "raw HTML tag": re.compile(r"<(div|span|a|img|p|br|script|style)\b"),
    "##LOC placeholder": re.compile(r"##LOC\["),
    "'undefined' name": re.compile(r" 'undefined'"),
    "control / zero-width char": re.compile(r"[\x00-\x08\x0b-\x1f\x7f​-‏﻿]"),
    "Mind2Web raw event ([tag] -> CLICK)": re.compile(r"Event: \[\w+\][^\n]*->"),
    "noop / wait / focus event": re.compile(r"Event: (noop|waited for the page|focus\()"),
    "drag dump event": re.compile(r"Event: drag '"),
    "two-line thought-less step": re.compile(r"^Step \d+:\n", re.M),
    "goal with 'Task N:' prefix": re.compile(r"^GOAL: (- )?Task \d+", re.M),
    "earlier final message in history": re.compile(r"(Action|Event): (send_msg_to_user|report_infeasible)"),
    "e-mail address in page": re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b"),
    "session-id-like URL parameter": re.compile(r"[?&;](sid|sessionid|session_id|auth_token|_gl)=(?!\[hidden\])[^&'\s]{12,}", re.I),
}


def main() -> None:
    d = pathlib.Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "data/phase1/final"
    for split in ("train", "val"):
        c, ex = collections.Counter(), {}
        n = 0
        target_static = sel_hidden = 0
        for i, line in enumerate(open(d / f"{split}.jsonl", encoding="utf-8"), 1):
            r = json.loads(line)
            if r.get("traj_id") == "retention":
                continue
            n += 1
            m = json.loads(r["messages"])
            u = m[1]["content"]
            for k, pat in CHECKS.items():
                if pat.search(u):
                    c[k] += 1
                    ex.setdefault(k, i)
            fn = m[2]["tool_calls"][0]["function"]
            a = json.loads(fn["arguments"])
            if a.get("bid") is not None and re.search(rf"^\t*\[{re.escape(str(a['bid']))}\] StaticText ", u, re.M):
                target_static += 1
            if fn["name"] == "select_option" and str(a.get("options", "")).lower() not in u.lower():
                sel_hidden += 1
        print(f"== {split}: {n} agent rows")
        for k in CHECKS:
            print(f"  {c[k]:6d}  {k}" + (f"   (e.g. line {ex[k]})" if c[k] else ""))
        print(f"  {target_static:6d}  target is StaticText")
        print(f"  {sel_hidden:6d}  select_option value not visible")


if __name__ == "__main__":
    main()
