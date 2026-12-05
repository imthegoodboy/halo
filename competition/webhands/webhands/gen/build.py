"""Turn episode files into Halo SFT rows (one row per trained step) and write a small stats summary.

Usage: python -m webhands.gen.build data/phase1/episodes_train.jsonl --out data/phase1/train.jsonl
"""

from __future__ import annotations

import argparse
import collections
import json
import pathlib

from webhands.gen.rollout import episode_rows


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("episodes", nargs="+")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    rows, status = [], collections.Counter()
    seen_eps = set()
    for path in args.episodes:
        for line in open(path, encoding="utf-8"):
            ep = json.loads(line)
            status[ep["status"]] += 1
            if ep["status"] != "ok" or ep["task_id"] in seen_eps:
                continue
            seen_eps.add(ep["task_id"])
            rows += episode_rows(ep, ep["task"])
    out = pathlib.Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"episodes: {dict(status)}  ->  {len(rows)} rows from {len(seen_eps)} episodes  ->  {out}")


if __name__ == "__main__":
    main()
