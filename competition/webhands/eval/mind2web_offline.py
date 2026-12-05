"""Mind2Web offline step eval (cross-task / cross-website / cross-domain test splits).

Each sampled test step is converted with the SAME converter and pruning as training
(webhands.public.mind2web_conv: render(parse(cleaned_html)) -> canon.normalize_axtree -> prune, bid =
backend_node_id). The model gets the goal, the gold history (all previous gold actions as history lines, no
thoughts; converter-style action strings) and the current page (URL unknown, as in training), and answers with one
tool call. Scored Mind2Web-style (MindAct metric):
  element accuracy = predicted bid is one of the gold positive candidates,
  operation F1     = token F1 between "OP value" strings (OP in CLICK/TYPE/SELECT; click, hover and press map to
                     CLICK like Mind2Web's `op` field; lower-cased, whitespace tokens),
  step success     = element correct and operation F1 == 1.
Steps whose gold element does not survive conversion/pruning stay in the sample and count as element misses
(reported separately as target_visible_rate and as metrics on the visible subset).

Sampling: a fixed, seeded subset of steps per split: steps are ranked by sha256(sample_seed|split|annotation_id|
step) and the first N are taken (default 300 per split; the sample seed defaults to the run seed, so the same seed
gives the same steps for every model). A tiny index (annotation ids + action counts only, no test content) is
cached in eval/.cache/. No test data (pages, goals, values, model reasoning about them) is ever written to disk:
the per-step log holds only ids, op types, bids and scores.

The test data is NOT shipped (password-protected zip on the Hugging Face dataset card of osunlp/Mind2Web); point
--m2w-dir (or MIND2WEB_TEST_DIR) at the extracted `test/` folder with test_task/, test_website/, test_domain/.

Usage (standalone): python eval/mind2web_offline.py --model M --base-url URL --steps 50 [--seed 0]
"""

from __future__ import annotations

import argparse
import collections
import json
import os
import time
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor, as_completed
from pathlib import Path

from common import ROOT, Deadline, Policy, add_model_args, compact_step, model_config, stable_int, write_jsonl

SPLITS = {"cross_task": "test_task", "cross_website": "test_website", "cross_domain": "test_domain"}
DEFAULT_DIR = ROOT / "data" / "public" / "raw" / "mind2web" / "test"
CACHE = Path(__file__).resolve().parent / ".cache"
OP_OF = {"click": "CLICK", "hover": "CLICK", "press": "CLICK", "fill": "TYPE", "select_option": "SELECT"}


def _iter_tasks(path: Path):
    import ijson
    with open(path, "rb") as f:
        yield from ijson.items(f, "item")


def _loads(x):
    return json.loads(x) if isinstance(x, str) else x


# ----------------------------------------------------------------------------- index (ids + counts only)

def _index_file(path: str) -> dict:
    rows, ops = [], collections.Counter()
    for pos, task in enumerate(_iter_tasks(Path(path))):
        acts = task.get("actions") or []
        rows.append([pos, str(task.get("annotation_id")), len(acts)])
        for a in acts:
            op = _loads(a.get("operation") or {})
            ops[f"{op.get('original_op')}->{op.get('op')}"] += 1
    return {"file": Path(path).name, "tasks": rows, "ops": dict(ops)}


def build_index(m2w_dir: Path, workers: int) -> dict:
    key = str(m2w_dir.resolve())
    cache = CACHE / "m2w_index.json"
    if cache.exists():
        idx = json.loads(cache.read_text(encoding="utf-8"))
        if idx.get("dir") == key:
            return idx
    files = {s: sorted((m2w_dir / d).glob(f"{d}_*.json"), key=lambda p: int(p.stem.rsplit("_", 1)[1]))
             for s, d in SPLITS.items()}
    jobs = [(s, p) for s, ps in files.items() for p in ps]
    if not jobs:
        raise FileNotFoundError(f"no Mind2Web test files under {m2w_dir}")
    out = {"dir": key, "splits": {s: [] for s in SPLITS}, "ops": collections.Counter()}
    with ProcessPoolExecutor(max_workers=max(1, min(workers, len(jobs)))) as ex:
        futs = {ex.submit(_index_file, str(p)): s for s, p in jobs}
        for fut in as_completed(futs):
            r = fut.result()
            out["splits"][futs[fut]].append({"file": r["file"], "tasks": r["tasks"]})
            out["ops"].update(r["ops"])
    for s in out["splits"]:
        out["splits"][s].sort(key=lambda r: int(Path(r["file"]).stem.rsplit("_", 1)[1]))
    out["ops"] = dict(out["ops"])
    CACHE.mkdir(parents=True, exist_ok=True)
    cache.write_text(json.dumps(out), encoding="utf-8")
    return out


def sample_steps(index: dict, split: str, n: int, sample_seed: int) -> dict[str, dict[int, list[int]]]:
    """{file: {task_pos: [step indices]}} for the n lowest-hash steps of the split."""
    allsteps = []
    for f in index["splits"][split]:
        for pos, ann, na in f["tasks"]:
            for k in range(na):
                allsteps.append((stable_int("m2w", sample_seed, split, ann, k), f["file"], pos, k))
    allsteps.sort()
    pick = collections.defaultdict(lambda: collections.defaultdict(list))
    for _, fname, pos, k in allsteps[: n if n > 0 else len(allsteps)]:
        pick[fname][pos].append(k)
    return {f: dict(v) for f, v in pick.items()}


def split_sizes(index: dict) -> dict:
    return {s: {"tasks": sum(len(f["tasks"]) for f in fs), "steps": sum(t[2] for f in fs for t in f["tasks"])}
            for s, fs in index["splits"].items()}


# ----------------------------------------------------------------------------- conversion (in memory only)

def _convert_file(path: str, split: str, picks: dict) -> list[dict]:
    from webhands import webfmt
    from webhands.public.canon import has_bid, normalize_axtree
    from webhands.public.mind2web_conv import parse, prune, render, to_action
    picks = {int(k): v for k, v in picks.items()}
    out = []
    for pos, task in enumerate(_iter_tasks(Path(path))):
        if pos not in picks:
            continue
        acts = task.get("actions") or []
        reprs = task.get("action_reprs") or []
        gold_hist = []
        for i, a in enumerate(acts):
            op = _loads(a.get("operation") or {})
            pos_c = [_loads(p) for p in (a.get("pos_candidates") or [])]
            tgt = next((p for p in pos_c if p.get("is_original_target")), pos_c[0] if pos_c else None)
            act = to_action(op, str(tgt["backend_node_id"])) if tgt else None
            if i in picks[pos]:
                full = normalize_axtree(render(parse(a.get("cleaned_html") or "")))
                obs = prune(full)
                pos_bids = sorted({str(p["backend_node_id"]) for p in pos_c})
                out.append({"split": split, "annotation_id": str(task.get("annotation_id")), "step": i,
                            "n_steps": len(acts), "goal": task.get("confirmed_task") or "", "history": list(gold_hist),
                            "obs": obs, "gold_op": (op.get("op") or "").upper(), "gold_value": op.get("value") or "",
                            "gold_original_op": (op.get("original_op") or "").upper(), "pos_bids": pos_bids,
                            "target_rendered": any(has_bid(full, b) for b in pos_bids),
                            "target_visible": any(has_bid(obs, b) for b in pos_bids)})
            if act and act["name"] in webfmt.ARG_ORDER:
                gold_hist.append({"thought": None, "action": webfmt.action_str(act["name"], act["args"])})
            else:
                gold_hist.append({"thought": None, "action": None,
                                  "note": str(reprs[i] if i < len(reprs) else "")[:120]})
    return out


def load_steps(m2w_dir: Path, n_per_split: int, sample_seed: int, workers: int, splits=None) -> tuple[list, dict]:
    index = build_index(m2w_dir, workers)
    jobs = []
    for split in (splits or SPLITS):
        for fname, picks in sample_steps(index, split, n_per_split, sample_seed).items():
            jobs.append((str(m2w_dir / SPLITS[split] / fname), split, {str(k): v for k, v in picks.items()}))
    steps = []
    with ProcessPoolExecutor(max_workers=max(1, min(workers, len(jobs)))) as ex:
        for fut in as_completed([ex.submit(_convert_file, *j) for j in jobs]):
            steps.extend(fut.result())
    steps.sort(key=lambda s: (s["split"], stable_int("order", s["annotation_id"], s["step"])))
    return steps, {"sizes": split_sizes(index), "ops": index.get("ops")}


# ----------------------------------------------------------------------------- scoring

def token_f1(pred: str, gold: str) -> float:
    p, g = set(pred.lower().split()), set(gold.lower().split())
    if not p and not g:
        return 1.0
    if not p or not g:
        return 0.0
    tp = len(p & g)
    if tp == 0:
        return 0.0
    prec, rec = tp / len(p), tp / len(g)
    return 2 * prec * rec / (prec + rec)


def score(step: dict, pol: dict) -> dict:
    gold_str = f"{step['gold_op']} {step['gold_value']}".strip() if step["gold_op"] != "CLICK" else "CLICK"
    if not pol["valid"]:
        return {"pred_op": None, "pred_bid": None, "element": 0, "op_f1": 0.0, "step_success": 0}
    name, args = pol["name"], pol["args"]
    op = OP_OF.get(name, name.upper())
    val = args.get("value") if name == "fill" else args.get("options") if name == "select_option" else ""
    pred_str = f"{op} {val}".strip() if op in ("TYPE", "SELECT") else op
    bid = args.get("bid")
    el = int(bid is not None and str(bid).strip() in step["pos_bids"])
    f1 = token_f1(pred_str, gold_str)
    return {"pred_op": op, "pred_bid": bid, "element": el, "op_f1": round(f1, 4),
            "step_success": int(el == 1 and f1 == 1.0)}


def run_step(policy: Policy, step: dict) -> dict:
    from webhands import webfmt
    user = webfmt.render_user(step["goal"], step["history"], None, step["obs"])
    pol = policy.act(user, key=f"m2w|{step['split']}|{step['annotation_id']}|{step['step']}")
    sc = score(step, pol)
    p = compact_step(pol)
    # log: ids, op types, bids, scores and error kinds only -- never test page text, goals, values or reasoning
    safe_policy = {"valid": p["valid"], "retried": p["retried"], "error": p.get("error"),
                   "api_error": p.get("api_error", False), "action_type": pol["name"]}
    return {"bench": "mind2web", "split": step["split"], "annotation_id": step["annotation_id"], "step": step["step"],
            "gold_op": step["gold_op"], "gold_original_op": step["gold_original_op"], "n_pos": len(step["pos_bids"]),
            "target_rendered": step["target_rendered"], "target_visible": step["target_visible"],
            "obs_chars": len(step["obs"]), **sc, "policy": safe_policy}


def _agg(rows: list[dict]) -> dict:
    n = len(rows)
    if not n:
        return {"n": 0}
    return {"n": n, "element_acc": round(100 * sum(r["element"] for r in rows) / n, 1),
            "op_f1": round(100 * sum(r["op_f1"] for r in rows) / n, 1),
            "step_sr": round(100 * sum(r["step_success"] for r in rows) / n, 1)}


def summarize(rows: list[dict], n_planned: dict, meta: dict) -> dict:
    out = {}
    for split in SPLITS:
        rs = [r for r in rows if r["split"] == split]
        if not rs and not n_planned.get(split):
            continue
        n = len(rs)
        inv = sum(1 for r in rs if not r["policy"]["valid"])
        out[split] = {**_agg(rs), "planned": n_planned.get(split, 0), "complete": n == n_planned.get(split, 0),
                      "target_visible_rate": round(100 * sum(r["target_visible"] for r in rs) / n, 1) if n else None,
                      "visible_subset": _agg([r for r in rs if r["target_visible"]]),
                      "invalid_rate": round(inv / n, 4) if n else None,
                      "first_try_invalid_rate": round(sum(r["policy"]["retried"] for r in rs) / n, 4) if n else None,
                      "pred_op_counts": dict(collections.Counter(r["pred_op"] or "INVALID" for r in rs)),
                      "split_size": (meta.get("sizes") or {}).get(split)}
    allr = rows
    out["all"] = {**_agg(allr), "invalid_rate": round(sum(1 for r in allr if not r["policy"]["valid"]) / len(allr), 4)
                  if allr else None}
    out["macro_step_sr"] = round(sum(out[s]["step_sr"] for s in SPLITS if s in out and out[s].get("n")) /
                                 max(1, sum(1 for s in SPLITS if s in out and out[s].get("n"))), 1)
    return out


def run(policy: Policy, m2w_dir: Path | None = None, n_per_split: int = 300, sample_seed: int = 0,
        workers: int = 32, cpu_workers: int | None = None, deadline: Deadline | None = None, log_path=None,
        verbose: bool = True) -> dict:
    m2w_dir = Path(m2w_dir or os.environ.get("MIND2WEB_TEST_DIR") or DEFAULT_DIR)
    if not m2w_dir.exists():
        return {"skipped": f"Mind2Web test dir not found: {m2w_dir} (set --m2w-dir / MIND2WEB_TEST_DIR)"}
    deadline = deadline or Deadline(None)
    t0 = time.time()
    steps, meta = load_steps(m2w_dir, n_per_split, sample_seed, cpu_workers or min(8, os.cpu_count() or 4))
    t_load = time.time() - t0
    planned = collections.Counter(s["split"] for s in steps)
    if verbose:
        print(f"[mind2web] {len(steps)} steps loaded in {t_load:.0f}s: {dict(planned)}", flush=True)
    rows = []
    with ThreadPoolExecutor(max_workers=workers) as ex:
        futs = [ex.submit(lambda s=s: None if deadline.passed() else run_step(policy, s)) for s in steps]
        for i, fut in enumerate(as_completed(futs), 1):
            r = fut.result()
            if r is not None:
                rows.append(r)
            if verbose and i % 25 == 0:
                print(f"[mind2web] {i}/{len(steps)}", flush=True)
    rows.sort(key=lambda r: (r["split"], r["annotation_id"], r["step"]))
    if log_path:
        write_jsonl(log_path, rows)
    summ = summarize(rows, dict(planned), meta)
    summ["sample"] = {"per_split": n_per_split, "sample_seed": sample_seed, "load_seconds": round(t_load, 1),
                      "rule": "n lowest sha256(m2w|sample_seed|split|annotation_id|step) per split"}
    return summ


def main() -> None:
    ap = argparse.ArgumentParser()
    add_model_args(ap)
    ap.add_argument("--steps", type=int, default=300, help="sampled steps per split")
    ap.add_argument("--sample-seed", type=int, default=None, help="defaults to --seed")
    ap.add_argument("--m2w-dir", default=None)
    ap.add_argument("--workers", type=int, default=32)
    ap.add_argument("--log", default=None)
    args = ap.parse_args()
    policy = Policy(model_config(args), args.seed)
    ss = args.seed if args.sample_seed is None else args.sample_seed
    summ = run(policy, args.m2w_dir, args.steps, ss, args.workers, log_path=args.log)
    print(json.dumps({"mind2web": summ, "usage": policy.stats()}, indent=1))


if __name__ == "__main__":
    main()
