"""Audit built rows: duplicates, contamination with test-only values, behaviour balance, text repetition.

Usage: python -m webhands.gen.audit data/phase1/train.jsonl [--val data/phase1/val.jsonl]
Exit code 1 if a hard check fails (contamination, exact duplicate rows, malformed rows).
"""

from __future__ import annotations

import argparse
import collections
import json
import re
import sys

from webhands import content
from webhands.tasks import REGISTRY


def test_only_strings() -> set[str]:
    """Entity names from the test pools + wording that exists only in the test theme."""
    out: set[str] = set()
    for name, key in (("people", lambda r: f"{r['first']} {r['last']}"), ("billers", lambda r: r["name"]),
                      ("merchants", lambda r: r["name"]), ("clinics", lambda r: r["name"]),
                      ("newsletters", lambda r: r["sender"])):
        out |= {key(r) for r in content.pool(name, "test")}
    for site in ("paywise", "quickmail", "browser"):
        train_vals = set(content.copy(site, "A").values()) | set(content.copy(site, "B").values())
        for v in content.copy(site, "C").values():
            if v not in train_vals and len(v) >= 12 and "{" not in v:
                out.add(v)
    return out


def load(path: str) -> list[dict]:
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def audit(rows: list[dict], label: str, test_strings: set[str]) -> list[str]:
    hard: list[str] = []
    n = len(rows)
    print(f"\n== {label}: {n} rows, {len({r['episode_id'] for r in rows})} episodes")
    # malformed
    for r in rows:
        m = json.loads(r["messages"])
        if [x["role"] for x in m] != ["system", "user", "assistant"] or not m[2].get("tool_calls"):
            hard.append(f"malformed row {r['episode_id']}#{r['step']}")
        call = m[2]["tool_calls"][0]["function"]
        json.loads(call["arguments"])
        if not m[2]["content"].strip():
            hard.append(f"empty thinking {r['episode_id']}#{r['step']}")
    # exact duplicates (same observation + same action)
    keys = collections.Counter()
    for r in rows:
        m = json.loads(r["messages"])
        keys[(m[1]["content"], m[2]["tool_calls"][0]["function"]["arguments"], m[2]["tool_calls"][0]["function"]["name"])] += 1
    dups = sum(c - 1 for c in keys.values() if c > 1)
    print(f"exact duplicate (obs, action) rows: {dups}")
    if dups:
        hard.append(f"{dups} duplicate rows")
    # contamination
    leaks = collections.Counter()
    for r in rows:
        text = r["messages"]
        for s in test_strings:
            if s in text:
                leaks[s] += 1
    if leaks:
        print("CONTAMINATION:", leaks.most_common(10))
        hard.append(f"{sum(leaks.values())} rows contain test-only strings")
    else:
        print("contamination: none")
    # balance
    for col in ("template", "action", "step_kind", "rationale_mode", "theme", "injection", "situation"):
        c = collections.Counter(str(r.get(col, "")) for r in rows)
        print(f"{col:15s} " + ", ".join(f"{k}:{v}" for k, v in c.most_common()))
    for col in ("inaccessible", "spoken", "cookie", "deny", "ambiguous"):
        print(f"{col:15s} {sum(1 for r in rows if r.get(col))} rows")
    # repetition of thinking text
    th = collections.Counter(json.loads(r["messages"])[2]["content"] for r in rows)
    rep = [(t, c) for t, c in th.most_common(5) if c > 1]
    print(f"distinct thinking texts: {len(th)}/{n}")
    for t, c in rep:
        print(f"  x{c}: {t[:110]}")
    opening = collections.Counter(" ".join(re.findall(r"[A-Za-z']+", json.loads(r["messages"])[2]["content"])[:4]).lower()
                                  for r in rows)
    print("most common openings:", opening.most_common(8))
    lens = sorted(len(json.loads(r["messages"])[2]["content"].split()) for r in rows)
    if lens:
        print(f"thinking words: min {lens[0]} median {lens[len(lens) // 2]} max {lens[-1]}")
    return hard


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("files", nargs="+")
    args = ap.parse_args()
    ts = test_only_strings()
    hard = []
    for p in args.files:
        hard += audit(load(p), p, ts)
    missing = set(REGISTRY) - {r["template"] for p in args.files for r in load(p)}
    if missing:
        print("templates with no rows:", sorted(missing))
    if hard:
        print("\nHARD FAILURES:")
        for h in hard[:30]:
            print(" -", h)
        sys.exit(1)
    print("\naudit passed")


if __name__ == "__main__":
    main()
