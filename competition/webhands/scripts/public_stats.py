"""Run every public-data loader and print dataset statistics and quality checks.

Usage:
    python scripts/public_stats.py                          # all sources, full pass
    python scripts/public_stats.py --only nnetnav-live synatra --limit 2000
    python scripts/public_stats.py --samples 2              # also print 2 trimmed raw sample steps per source
    python scripts/public_stats.py --json data/public/stats.json

Per source: trajectories, steps, observation kind and length (median/p90 chars), action distribution
(normalized and raw verbs), thought coverage, top-15 sites and domains, success labels, and quality flags
(mojibake, model chat tokens, internal URLs, private-use glyphs, broken element references,
truncated observations, duplicate trajectories / goals, steps without observations).
"""

from __future__ import annotations

import argparse
import collections
import hashlib
import json
import pathlib
import re
import statistics
import sys
import time

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

from webhands.public.loaders import SOURCES, iter_source  # noqa: E402

MOJIBAKE = re.compile(r"\xc3[\x80-\xbf]|\xe2\N{EURO SIGN}|\xc2[\xa0-\xbf]|\N{REPLACEMENT CHARACTER}|\xf0\N{LATIN CAPITAL LETTER Y WITH DIAERESIS}")
CHAT_TOKENS = re.compile(r"<\|(?:start_header_id|end_header_id|eot_id|begin_of_text|im_start|im_end|endoftext|eom_id)\|>|\[/?INST\]|<</?SYS>>")
INTERNAL_URL = re.compile(r"ec2-[\d-]+\.[\w.-]*amazonaws\.com|\blocalhost:\d+|127\.0\.0\.1|\b10\.\d+\.\d+\.\d+:\d+|192\.168\.\d+\.\d+")
PUA = re.compile("[" + chr(0xE000) + "-" + chr(0xF8FF) + "]")
LITERAL_ESCAPE = re.compile(r"\\u[0-9a-fA-F]{4}|\\x[0-9a-fA-F]{2}")
BASE64_BLOB = re.compile(r"data:[\w/+.-]+;base64,|[A-Za-z0-9+/]{300,}")
OBS_SCAN_CHARS = 200_000  # regex checks look at the first N chars of each observation


def pct(xs: list[int], q: float) -> int:
    if not xs:
        return 0
    xs = sorted(xs)
    return xs[min(len(xs) - 1, int(q * (len(xs) - 1) + 0.5))]


def bid_present(bid: str, obs: str, kind: str) -> bool:
    if kind == "html":
        return f'backend_node_id="{bid}"' in obs or f'bid="{bid}"' in obs or f"id={bid} " in obs
    return f"[{bid}]" in obs


def looks_truncated(obs: str, kind: str) -> bool:
    tail = obs.rstrip()
    if kind == "html":
        return not tail.endswith(">")
    last = tail.rsplit("\n", 1)[-1]
    return last.count("'") % 2 == 1 or tail.endswith(("...", "…")) or "[truncated]" in tail[-200:].lower()


def verb_of(raw: str | None) -> str:
    if not raw:
        return "<none>"
    s = raw.strip()
    if s.startswith("{"):
        try:
            d = json.loads(s)
            return str(d.get("original_op") or d.get("op"))
        except json.JSONDecodeError:
            pass
    m = re.match(r"[A-Za-z_]+", s)
    return m.group(0) if m else s[:12]


def trim(s: str | None, max_lines: int, max_chars: int = 160) -> str | None:
    if s is None:
        return None
    lines = s.splitlines()
    out = [ln if len(ln) <= max_chars else ln[:max_chars] + " ..." for ln in lines[:max_lines]]
    if len(lines) > max_lines:
        out.append(f"... [{len(lines) - max_lines} more lines, {len(s)} chars total]")
    return "\n".join(out)


def sample_step(traj: dict, i: int) -> str:
    st = traj["steps"][i]
    head = {k: traj[k] for k in ("source", "traj_id", "site", "domain", "goal", "success", "license")}
    body = {k: st[k] for k in ("url", "obs_kind", "action", "raw_action")}
    return "\n".join([
        json.dumps(head, ensure_ascii=False),
        f"step {i + 1}/{len(traj['steps'])}: " + json.dumps(body, ensure_ascii=False)[:600],
        "thought: " + (trim(st["thought"], 6) or "None"),
        "obs_text:\n" + (trim(st["obs_text"], 30) or "None"),
    ])


def run(name: str, limit: int | None, n_samples: int) -> dict:
    t0 = time.time()
    n_traj = n_steps = 0
    steps_per = []
    obs_len, obs_kind = [], collections.Counter()
    act_norm, act_raw = collections.Counter(), collections.Counter()
    sites, domains, success = collections.Counter(), collections.Counter(), collections.Counter()
    lic = collections.Counter()
    q = collections.Counter()
    thought_steps = 0
    traj_hashes, goals = collections.Counter(), collections.Counter()
    exec_match = collections.Counter()
    meta_c = collections.defaultdict(collections.Counter)
    samples = []
    for traj in iter_source(name, limit=limit):
        n_traj += 1
        steps = traj["steps"]
        n_steps += len(steps)
        steps_per.append(len(steps))
        sites[traj["site"] or "<none>"] += 1
        domains[traj["domain"] or "<none>"] += 1
        success[str(traj["success"])] += 1
        lic[traj["license"]] += 1
        goals[(traj["goal"] or "").strip().lower()] += 1
        traj_hashes[hashlib.md5(json.dumps([traj["goal"], [s["raw_action"] for s in steps]], ensure_ascii=False).encode()).hexdigest()] += 1
        meta = traj.get("meta") or {}
        for k in ("split", "model_id", "judge_status", "dataset"):
            if k in meta:
                meta_c[k][str(meta[k])] += 1
        for m in meta.get("label_matches_exec") or []:
            exec_match[str(m)] += 1
        texts = [traj["goal"] or ""]
        for st in steps:
            a = st["action"]
            act_norm[a["name"]] += 1
            act_raw[verb_of(st["raw_action"])] += 1
            if st["thought"]:
                thought_steps += 1
                texts.append(st["thought"])
            if st["raw_action"]:
                texts.append(st["raw_action"])
            obs = st["obs_text"]
            if obs is None:
                q["steps_without_obs"] += 1
            else:
                obs_kind[st["obs_kind"]] += 1
                obs_len.append(len(obs))
                head = obs[:OBS_SCAN_CHARS]
                q["obs_mojibake"] += bool(MOJIBAKE.search(head))
                q["obs_chat_tokens"] += bool(CHAT_TOKENS.search(head))
                q["obs_internal_url"] += bool(INTERNAL_URL.search(head))
                q["obs_private_use_glyphs"] += bool(PUA.search(head))
                q["obs_literal_escapes"] += bool(LITERAL_ESCAPE.search(head))
                q["obs_base64_blob"] += bool(BASE64_BLOB.search(head))
                q["obs_truncated_heuristic"] += looks_truncated(obs, st["obs_kind"])
                bid = a["args"].get("bid")
                if bid:
                    q["actions_with_bid"] += 1
                    q["broken_bid_ref"] += not bid_present(str(bid), obs, st["obs_kind"])
            if a["name"] in ("click", "fill", "select_option", "hover") and not a["args"].get("bid"):
                q["element_action_without_bid"] += 1
            if st["url"]:
                q["steps_with_url"] += 1
                q["url_internal"] += bool(INTERNAL_URL.search(st["url"]))
        joined = "\n".join(texts)
        q["traj_text_mojibake"] += bool(MOJIBAKE.search(joined))
        q["traj_text_chat_tokens"] += bool(CHAT_TOKENS.search(joined))
        if n_samples and len(samples) < n_samples and steps:
            samples.append(sample_step(traj, 0 if not samples else len(steps) // 2))
    dup_traj = sum(c - 1 for c in traj_hashes.values() if c > 1)
    dup_goal = sum(c - 1 for g, c in goals.items() if c > 1 and g)
    top_sites = [(s, c, round(c / max(n_traj, 1), 4)) for s, c in sites.most_common(15)]
    stats = {
        "source": name, "seconds": round(time.time() - t0, 1), "license": dict(lic),
        "trajectories": n_traj, "steps": n_steps,
        "steps_per_traj_median": statistics.median(steps_per) if steps_per else 0, "steps_per_traj_p90": pct(steps_per, 0.9),
        "obs_kind": dict(obs_kind), "obs_chars_median": int(statistics.median(obs_len)) if obs_len else 0,
        "obs_chars_p90": pct(obs_len, 0.9), "obs_chars_max": max(obs_len) if obs_len else 0,
        "actions_normalized": dict(act_norm.most_common()), "actions_raw_verbs": dict(act_raw.most_common(25)),
        "thought_coverage": round(thought_steps / max(n_steps, 1), 4),
        "distinct_sites": len([s for s in sites if s != "<none>"]), "top15_sites": top_sites,
        "top15_sites_share": round(sum(c for _, c, _ in top_sites if _ != "<none>") / max(n_traj, 1), 4),
        "domains": dict(domains.most_common(20)), "success": dict(success),
        "quality": dict(q), "duplicate_trajectories": dup_traj, "duplicate_goals": dup_goal,
        "distinct_goals": len(goals), "meta": {k: dict(v.most_common(10)) for k, v in meta_c.items()},
    }
    if exec_match:
        stats["label_matches_exec"] = dict(exec_match)
    stats["samples"] = samples
    return stats


def show(s: dict) -> None:
    print(f"\n=== {s['source']}  ({s['seconds']}s)  license={s['license']}")
    print(f"trajectories {s['trajectories']:,}  steps {s['steps']:,}  steps/traj median {s['steps_per_traj_median']} p90 {s['steps_per_traj_p90']}")
    print(f"obs kind {s['obs_kind']}  chars median {s['obs_chars_median']:,} p90 {s['obs_chars_p90']:,} max {s['obs_chars_max']:,}")
    print(f"actions (normalized) {s['actions_normalized']}")
    print(f"actions (raw verbs)  {s['actions_raw_verbs']}")
    print(f"thought coverage {s['thought_coverage']:.1%}   success {s['success']}")
    print(f"distinct sites {s['distinct_sites']}  top-15 share {s['top15_sites_share']:.1%}")
    print("top sites " + ", ".join(f"{n} {sh:.1%}" for n, _, sh in s["top15_sites"]))
    print(f"domains {s['domains']}")
    print(f"quality {s['quality']}")
    print(f"duplicates: trajectories {s['duplicate_trajectories']}  goals {s['duplicate_goals']} (distinct goals {s['distinct_goals']})")
    if s.get("label_matches_exec"):
        print(f"label == executed next action: {s['label_matches_exec']}")
    if s["meta"]:
        print(f"meta {s['meta']}")
    for i, smp in enumerate(s["samples"]):
        print(f"--- sample {i + 1}\n{smp}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", nargs="*", default=None, help=f"subset of {list(SOURCES)}")
    ap.add_argument("--limit", type=int, default=None, help="max trajectories per source")
    ap.add_argument("--samples", type=int, default=0)
    ap.add_argument("--json", type=str, default=None, help="write all stats to this JSON file")
    args = ap.parse_args()
    names = args.only or list(SOURCES)
    out = []
    for name in names:
        try:
            s = run(name, args.limit, args.samples)
        except FileNotFoundError as e:
            print(f"\n=== {name}: missing files ({e})")
            continue
        if s["trajectories"] == 0:
            print(f"\n=== {name}: no local files found ({SOURCES[name][1]})")
            continue
        show(s)
        out.append(s)
    if args.json:
        pathlib.Path(args.json).write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
