"""Convert public sources into the canonical intermediate schema (data/public/clean/*.jsonl) and print stats.

Usage: python scripts/convert_public.py [mind2web] [gobrowse]
"""

from __future__ import annotations

import collections
import json
import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from webhands.public import gobrowse_conv, mind2web_conv  # noqa: E402

OUT = ROOT / "data" / "public" / "clean"


def run(name: str, mod, out_name: str) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    stats: dict = {}
    n_traj = n_steps = 0
    acts, sites, domains = collections.Counter(), collections.Counter(), collections.Counter()
    path = OUT / out_name
    with path.open("w", encoding="utf-8") as f:
        for rec in mod.convert(stats):
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            n_traj += 1
            n_steps += len(rec["steps"])
            sites[rec["site"]] += len(rec["steps"])
            domains[rec["domain"]] += len(rec["steps"])
            acts.update(s["action"]["name"] for s in rec["steps"])
    print(mod.summarize(stats))
    print(f"  wrote {n_traj} trajectories / {n_steps} steps -> {path}")
    print(f"  actions: {dict(acts.most_common())}")
    print(f"  sites: {len(sites)} distinct; top: {sites.most_common(8)}")
    print(f"  domains: {dict(domains.most_common())}")


if __name__ == "__main__":
    which = set(sys.argv[1:]) or {"mind2web", "gobrowse"}
    if "mind2web" in which:
        run("mind2web", mind2web_conv, "mind2web_train.jsonl")
    if "gobrowse" in which:
        run("gobrowse", gobrowse_conv, "gobrowse_qwen.jsonl")
