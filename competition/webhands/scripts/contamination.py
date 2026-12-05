"""Contamination check: training goals vs benchmark tasks (Mind2Web test splits, MiniWoB task list).

Reports exact goal matches and 13-gram overlaps. Reads Mind2Web test locally (never copied anywhere).
Usage: python scripts/contamination.py data/phase1/final/train.jsonl
"""

from __future__ import annotations

import glob
import json
import pathlib
import re
import sys

ROOT = pathlib.Path(__file__).resolve().parents[1]


def norm(t: str) -> str:
    return re.sub(r"\s+", " ", re.sub(r"[^a-z0-9 ]", " ", t.lower())).strip()


def grams(t: str, n: int = 13) -> set:
    w = norm(t).split()
    return {" ".join(w[i:i + n]) for i in range(len(w) - n + 1)}


def train_goals(path: str) -> list[str]:
    out = []
    for line in open(path, encoding="utf-8"):
        r = json.loads(line)
        if r.get("traj_id") == "retention":
            continue
        m = json.loads(r["messages"])
        u = m[1]["content"]
        if u.startswith("GOAL: "):
            out.append(u.split("\n", 1)[0][6:])
    return sorted(set(out))


def mind2web_test_tasks() -> list[str]:
    tasks = []
    for p in glob.glob(str(ROOT / "data/public/raw/mind2web/test/**/*.json"), recursive=True):
        try:
            data = json.load(open(p, encoding="utf-8"))
        except Exception:
            continue
        for t in data if isinstance(data, list) else []:
            if isinstance(t, dict) and t.get("confirmed_task"):
                tasks.append(t["confirmed_task"])
    return sorted(set(tasks))


def miniwob_tasks() -> list[str]:
    p = ROOT / "eval" / "miniwob_tasks.txt"
    return [l.strip().replace("-", " ") for l in open(p, encoding="utf-8") if l.strip()] if p.exists() else []


def main() -> None:
    goals = train_goals(sys.argv[1] if len(sys.argv) > 1 else str(ROOT / "data/phase1/final/train.jsonl"))
    print(f"distinct training goals: {len(goals)}")
    for name, tasks in (("Mind2Web test (all splits)", mind2web_test_tasks()), ("MiniWoB task names", miniwob_tasks())):
        tset = {norm(t) for t in tasks}
        exact = [g for g in goals if norm(g) in tset]
        tg = set().union(*(grams(t) for t in tasks)) if tasks else set()
        overlap = [g for g in goals if grams(g) & tg]
        print(f"{name}: {len(tasks)} tasks | exact goal matches: {len(exact)} | 13-gram overlaps: {len(overlap)}")
        for g in (exact + overlap)[:5]:
            print("   e.g.", g[:120])


if __name__ == "__main__":
    main()
