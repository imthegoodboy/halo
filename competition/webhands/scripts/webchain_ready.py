"""Write a sub-plan with the WebChain trajectories whose AXTrees are all downloaded and not yet built.

Usage: python scripts/webchain_ready.py data/public/raw/webchain/plan_1800.json --out data/public/raw/webchain/ready_1.json
       [--exclude data/phase1/web/webchain_a_episodes.jsonl ...]
"""

from __future__ import annotations

import argparse
import json
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

from webhands.public import webchain as wc  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("plan")
    ap.add_argument("--out", required=True)
    ap.add_argument("--exclude", nargs="*", default=[])
    args = ap.parse_args()
    plan = json.loads(pathlib.Path(args.plan).read_text(encoding="utf-8"))
    done = set()
    for p in args.exclude:
        for line in open(p, encoding="utf-8"):
            done.add(json.loads(line)["traj_id"])
    acts = wc.load_actions(["trace_uid", "source_step_index", "ax_tree_url"], trace_uids=plan["trace_uids"])
    ready = []
    for uid, g in acts.groupby("trace_uid", sort=False):
        if uid in done:
            continue
        urls = [u for u in g["ax_tree_url"].fillna("") if u]
        if urls and all(wc.axt_cache_path(u, wc.AXT_DIR).exists() for u in urls):
            ready.append(uid)
    sub = {**plan, "trace_uids": ready, "urls": []}
    pathlib.Path(args.out).write_text(json.dumps(sub), encoding="utf-8")
    print(f"{len(ready)} of {len(plan['trace_uids'])} trajectories ready (excluding {len(done)} already built) -> {args.out}")


if __name__ == "__main__":
    main()
