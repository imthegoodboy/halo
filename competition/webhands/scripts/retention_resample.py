"""Rejection sampling for general-skill (retention) rows that the strict judge rejected.

gpt-oss-20b answers the same prompt again with a new seed (same filters as webhands/gen/retention.py: math must match
the gold number, tool use must match the reference behaviour, no empty / cut-off answers). The strict judge checks the
new answer; the first passing answer replaces the rejected row. The data stays the model's own answers (self-
distillation); the judge only filters.

Writes data/phase1/retention_v2.jsonl = original rows not rejected + passing resamples, and logs every attempt to
data/phase1/judge_extra/retention_resample.jsonl. Stops calling OpenRouter once --cap-usd is spent.

Usage: python scripts/retention_resample.py [--attempts 2] [--cap-usd 0.6] [--workers 12]
"""

from __future__ import annotations

import argparse
import json
import pathlib
import sys
import threading
from concurrent.futures import ThreadPoolExecutor

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

import judge_extra as J  # noqa: E402
from webhands.gen import retention as R  # noqa: E402
from webhands.llm import LLM  # noqa: E402

SRC = ROOT / "data" / "phase1" / "retention.jsonl"
VERDICTS = ROOT / "data" / "phase1" / "judge_extra" / "retention.jsonl"
OUT = ROOT / "data" / "phase1" / "retention_v2.jsonl"
LOG = ROOT / "data" / "phase1" / "judge_extra" / "retention_resample.jsonl"


def item_of(row: dict) -> tuple[str, dict]:
    """Rebuild the retention.py work item (prompt, tools, reference) from a finished row."""
    kind = row["subset"].split("/", 1)[1]
    m = json.loads(row["messages"])
    it = {"messages": m[:-1]}
    tools = json.loads(row.get("tools") or "[]")
    if tools:
        it["tools"] = tools
    if kind == "tools":
        it["ref_tool"] = bool(m[-1].get("tool_calls"))
    if kind == "math":
        it["gold"] = R.final_number(m[-1].get("content", "")) or ""
    return kind, it


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--attempts", type=int, default=2)
    ap.add_argument("--cap-usd", type=float, default=0.6)
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--limit", type=int, default=0, help="smoke test: only the first N rejected rows, write nothing")
    args = ap.parse_args()

    rows = [json.loads(line) for line in open(SRC, encoding="utf-8")]
    verdict = {}
    for line in open(VERDICTS, encoding="utf-8"):
        try:
            d = json.loads(line)
        except json.JSONDecodeError:
            continue
        verdict[d["key"]] = d.get("ok")
    rejected = [(i, r) for i, r in enumerate(rows) if verdict.get(J.key_of(r)) is not True]   # unjudged too
    kept = [r for r in rows if verdict.get(J.key_of(r)) is True]
    print(f"{len(rows)} rows: {len(kept)} kept, {len(rejected)} rejected -> resampling up to {args.attempts}x")
    if args.limit:
        rejected = rejected[:args.limit]

    pools = J.make_pools()
    lock = threading.Lock()
    log = open(LOG, "a", encoding="utf-8")
    capped = threading.Event()

    def work(job):
        i, row = job
        kind, it = item_of(row)
        medium = row.get("reasoning_effort") == "medium"
        for a in range(1, args.attempts + 1):
            if LLM.spent_usd >= args.cap_usd:
                capped.set()
                return None
            # distill() picks effort from idx parity (odd -> medium, math always medium): keep the original effort
            idx = a * 1_000_000 + 2 * i + (1 if medium else 0)
            new = R.distill(kind, it, idx)
            res = {"src_key": J.key_of(row), "attempt": a, "kind": kind}
            if new is None:
                res["status"] = "filtered"
            else:
                v = J.judge_one(pools, "retention", J.retention_prompt(new))
                res.update(status="judged", ok=v["ok"], verdict=v["verdict"], key=J.key_of(new))
            with lock:
                log.write(json.dumps(res, ensure_ascii=False) + "\n")
                log.flush()
            if new is not None and res.get("ok") is True:
                new["resampled"] = a
                return new
        return None

    with ThreadPoolExecutor(args.workers) as ex:
        fixed = [r for r in ex.map(work, rejected) if r]
    log.close()

    by_kind: dict = {}
    for r in fixed:
        k = r["subset"]
        by_kind[k] = by_kind.get(k, 0) + 1
    if args.limit:
        print(f"smoke test: recovered {len(fixed)} of {len(rejected)} {by_kind}; spent ~${LLM.spent_usd:.4f}")
        return
    with open(OUT, "w", encoding="utf-8") as f:
        for r in kept + fixed:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"recovered {len(fixed)} of {len(rejected)} {by_kind}; wrote {len(kept) + len(fixed)} rows to {OUT.name}; "
          f"spent ~${LLM.spent_usd:.3f}" + ("  (spend cap reached)" if capped.is_set() else ""))


if __name__ == "__main__":
    main()
