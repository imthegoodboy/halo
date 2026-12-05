"""Action-level judge over every polished agent row (verdicts are filters, never training text).

The build judge checked that each step's reasoning is grounded and sensible. Independent reviews still found about 1
in 10 human demo steps that loop, detour, contradict the goal (wrong dates / places) or do something unrequested, and
free-mode rows were never judged. This pass asks a judge from another family (GLM) three strict questions about the
ACTION itself and drops rows that fail.

Writes data/phase1/judge_extra/actions.jsonl ({"key": sha256(messages), "ok": bool|None, "verdict": {...}});
resumable (finished verdicts are kept, errors are retried).

Usage: python scripts/judge_actions.py [--only webchain_a ...] [--limit N] [--workers 16]
"""

from __future__ import annotations

import argparse
import hashlib
import json
import pathlib
import sys
import threading
from concurrent.futures import ThreadPoolExecutor

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

import judge_extra as J  # noqa: E402
from webhands.llm import extract_json  # noqa: E402

SRC = ROOT / "data" / "phase1" / "web_polished"
OUT = ROOT / "data" / "phase1" / "judge_extra" / "actions.jsonl"
NAMES = ["webchain_a", "webchain_b", "webchain_c", "mind2web", "gobrowse", "env"]

PROMPT = """You review ONE step of a web agent that sees only the text below (an accessibility tree; ids in
brackets). Training data must contain only good steps, so be strict but fair.

=== WHAT THE AGENT SEES ===
{user}
=== END ===

AGENT'S REASONING: {thinking}
AGENT'S ACTION: {action}

Answer each question:
1. progress: Is this action a sensible next step toward the GOAL from this exact page and history? Fail it if it
   repeats something the history shows was already done, loops, goes on a pointless detour, or ignores a clearly
   more direct way that is visible on the page.
2. faithful: Does the action respect the GOAL's specifics (dates and weekdays, places, names, quantities, options)
   and avoid side effects the GOAL did not ask for (saving, buying, deleting, posting, changing settings)?
3. reasoning: Does the reasoning describe the page truthfully and justify exactly this action (same element, same
   kind of action, no invented facts)?
Important: accessibility trees often list items of closed menus, collapsed sections and dropdowns even though they
cannot be clicked yet. Opening a menu, expanding a section or focusing a dropdown before using its items is a
sensible step: do NOT fail it just because the items already appear in the tree.
For a final message (send_msg_to_user) also fail "progress" if the GOAL is not actually achieved or answered yet.
Return JSON only: {{"progress": true|false, "faithful": true|false, "reasoning": true|false, "problem": "short"}}"""


def key_of(r: dict) -> str:
    return hashlib.sha256(r["messages"].encode()).hexdigest()


def jobs(names: list[str]) -> list[tuple[str, str]]:
    out = []
    for name in names:
        for line in open(SRC / f"{name}_rows.jsonl", encoding="utf-8"):
            r = json.loads(line)
            m = json.loads(r["messages"])
            fn = m[2]["tool_calls"][0]["function"]
            action = f"{fn['name']}({fn['arguments']})"
            out.append((key_of(r), PROMPT.format(user=m[1]["content"], thinking=m[2].get("content") or "",
                                                 action=action)))
    return out


def judge(pools, prompt: str) -> dict:
    msgs = [{"role": "user", "content": prompt}]
    v, err, used = None, None, None
    for attempt in range(3):
        try:
            used, rep = pools[0 if attempt == 0 else 1].chat(msgs, seed=attempt, tries=3)
            v = extract_json(rep.content)
            if isinstance(v, list):
                v = next((x for x in v if isinstance(x, dict)), None)
            if not isinstance(v, dict):
                raise ValueError("no JSON object")
            break
        except Exception as e:
            err = e
    if v is None:
        return {"ok": None, "verdict": {"error": str(err)[:100]}}
    ok = bool(v.get("progress")) and bool(v.get("faithful")) and bool(v.get("reasoning"))
    return {"ok": ok, "verdict": v, "judge": used}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", nargs="*", default=NAMES)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--out", default=str(OUT))
    args = ap.parse_args()
    out_path = pathlib.Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    todo_all = jobs(args.only)
    if args.limit:
        import random
        random.Random(7).shuffle(todo_all)
        todo_all = todo_all[:args.limit]
    done = {}
    if out_path.exists():
        for line in open(out_path, encoding="utf-8"):
            try:
                d = json.loads(line)
            except json.JSONDecodeError:
                continue
            if d.get("ok") is not None:
                done[d["key"]] = d
    todo = [j for j in todo_all if j[0] not in done]
    print(f"{len(todo_all)} rows; {len(done)} already judged; {len(todo)} to do", flush=True)
    with open(out_path, "w", encoding="utf-8") as f:
        for d in done.values():
            f.write(json.dumps(d, ensure_ascii=False) + "\n")
    pools = J.make_pools()
    lock = threading.Lock()
    n = {"ok": 0, "bad": 0, "err": 0}
    with open(out_path, "a", encoding="utf-8") as f, ThreadPoolExecutor(args.workers) as ex:
        for (key, _), res in zip(todo, ex.map(lambda j: judge(pools, j[1]), todo)):
            with lock:
                f.write(json.dumps({"key": key, **res}, ensure_ascii=False) + "\n")
                f.flush()
            n["ok" if res["ok"] else "bad" if res["ok"] is False else "err"] += 1
    print(n)


if __name__ == "__main__":
    main()
