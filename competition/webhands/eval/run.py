"""WebHands eval: practice sites + Mind2Web offline + MiniWoB++ under one time budget.

    bash eval/run.sh --model <MODEL> --seed <SEED> [--base-url http://localhost:8000/v1]

Writes eval/results/<model-slug>_seed<N>.json and .md, per-episode logs under eval/results/logs/<model-slug>_seed<N>/,
and refreshes eval/results/summary.md (mean +- std over seeds for every model with results).
Order: sites -> Mind2Web -> MiniWoB. Each benchmark gets a share of the remaining budget; work that is not started
before its deadline is skipped and the summary marks the benchmark `complete: false`.
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import platform
import statistics
import sys
import time
from pathlib import Path

from common import ROOT, Deadline, Policy, add_model_args, model_config, slug

HERE = Path(__file__).resolve().parent
SHARES = {"sites": 0.2, "mind2web": 0.35, "miniwob": 1.0}     # fraction of the REMAINING budget at start


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_model_args(ap)
    ap.add_argument("--benchmarks", default="sites,mind2web,miniwob")
    ap.add_argument("--time-budget-min", type=float, default=38.0, help="wall-clock budget for this run (3 seeds ~ 2h)")
    ap.add_argument("--concurrency", type=int, default=32, help="parallel model requests (sites, Mind2Web)")
    ap.add_argument("--sites-tasks", type=int, default=0, help="0 = all 73 capability test tasks")
    ap.add_argument("--m2w-steps", type=int, default=300, help="sampled steps per Mind2Web split")
    ap.add_argument("--m2w-sample-seed", type=int, default=None, help="defaults to --seed")
    ap.add_argument("--m2w-dir", default=None, help="extracted Mind2Web test/ dir (or MIND2WEB_TEST_DIR)")
    ap.add_argument("--mw-tasks", "--tasks", dest="mw_tasks", type=int, default=0, help="MiniWoB tasks, 0 = all 125")
    ap.add_argument("--mw-episodes", "--episodes-per-task", dest="mw_episodes", type=int, default=3)
    ap.add_argument("--mw-workers", type=int, default=16, help="parallel MiniWoB browsers (processes)")
    ap.add_argument("--mw-obs", default="canon", choices=["canon", "raw"],
                    help="canon = normalize_axtree (training format, default); raw = diagnostic only")
    ap.add_argument("--out", default=str(HERE / "results"))
    ap.add_argument("--name", default=None, help="result name (default: <model-slug>_seed<N>)")
    args = ap.parse_args()

    cfg = model_config(args)
    name = args.name or f"{slug(args.model)}_seed{args.seed}"
    out = Path(args.out)
    logs = out / "logs" / name
    logs.mkdir(parents=True, exist_ok=True)
    benches = [b.strip() for b in args.benchmarks.split(",") if b.strip()]
    t_start = time.time()
    t_end = t_start + args.time_budget_min * 60
    policy = Policy(cfg, args.seed)          # in-process client (sites, Mind2Web); MiniWoB workers make their own
    res = {"name": name, "model": cfg.public(), "seed": args.seed,
           "started": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
           "time_budget_min": args.time_budget_min, "host": {"python": sys.version.split()[0],
                                                             "platform": platform.platform()},
           "args": {k: v for k, v in vars(args).items() if k not in ("api_key_env",)}, "benchmarks": {}}
    print(f"== WebHands eval {name}: {benches}, budget {args.time_budget_min:.0f} min", flush=True)
    for b in benches:
        left = t_end - time.time()
        dl = Deadline(max(0.0, left * SHARES.get(b, 1.0)))
        t0 = time.time()
        print(f"== {b} (deadline in {dl.left() / 60:.1f} min)", flush=True)
        try:
            if b == "sites":
                import sites
                summ = sites.run(policy, args.sites_tasks, args.seed, args.concurrency, dl, logs / "sites.jsonl")
            elif b == "mind2web":
                import mind2web_offline as m2w
                ss = args.seed if args.m2w_sample_seed is None else args.m2w_sample_seed
                summ = m2w.run(policy, args.m2w_dir, args.m2w_steps, ss, args.concurrency, deadline=dl,
                               log_path=logs / "mind2web.jsonl")
            elif b == "miniwob":
                import miniwob
                summ = miniwob.run(cfg, args.seed, args.mw_tasks, args.mw_episodes, args.mw_workers, dl,
                                   logs / "miniwob.jsonl", obs_mode=args.mw_obs)
            else:
                summ = {"skipped": f"unknown benchmark {b}"}
        except Exception as err:                     # one broken benchmark must not lose the others
            import traceback
            traceback.print_exc()
            summ = {"error": f"{type(err).__name__}: {str(err)[:500]}"}
        summ["seconds"] = round(time.time() - t0, 1)
        res["benchmarks"][b] = summ
        save(res, policy, out, name, t_start)
        print(f"== {b} done in {summ['seconds'] / 60:.1f} min: {headline(b, summ)}", flush=True)
    save(res, policy, out, name, t_start)
    write_summary(out)
    print(f"== wrote {out / (name + '.json')} and {out / (name + '.md')}", flush=True)


def save(res: dict, policy: Policy, out: Path, name: str, t_start: float) -> None:
    res["wall_minutes"] = round((time.time() - t_start) / 60, 2)
    res["finished"] = dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds")
    usage = policy.stats()
    mw = res["benchmarks"].get("miniwob", {}).get("usage")
    if mw:
        for k in ("calls", "tokens_in", "tokens_out"):
            usage[k] += mw.get(k, 0)
        usage["cost_usd_reported"] = round(usage["cost_usd_reported"] + mw.get("cost_usd_reported", 0.0), 4)
    res["usage"] = usage
    steps = inv = first = 0
    for b, s in res["benchmarks"].items():
        if b == "mind2web":
            for sp in ("cross_task", "cross_website", "cross_domain"):
                x = s.get(sp) or {}
                if x.get("n"):
                    steps += x["n"]
                    inv += round(x["invalid_rate"] * x["n"])
                    first += round(x["first_try_invalid_rate"] * x["n"])
        elif s.get("steps"):
            steps += s["steps"]
            inv += s["invalid_actions"]
            first += s["first_try_invalid"]
    res["invalid_actions"] = {"steps": steps, "invalid": inv, "invalid_rate": round(inv / steps, 4) if steps else None,
                              "first_try_invalid_rate": round(first / steps, 4) if steps else None}
    (out / f"{name}.json").write_text(json.dumps(res, indent=1, ensure_ascii=False), encoding="utf-8")
    (out / f"{name}.md").write_text(markdown(res), encoding="utf-8")


def headline(b: str, s: dict) -> str:
    if s.get("error") or s.get("skipped"):
        return s.get("error") or s.get("skipped")
    if b == "sites":
        return f"success {s['success_rate']}% (held-out {s['heldout_success_rate']}%), n={s['episodes']}/{s['planned']}"
    if b == "miniwob":
        return f"success {s['success_rate']}%, n={s['episodes']}/{s['planned']}"
    if b == "mind2web":
        return " | ".join(f"{sp}: ele {s[sp]['element_acc']} opF1 {s[sp]['op_f1']} SR {s[sp]['step_sr']}"
                          for sp in ("cross_task", "cross_website", "cross_domain") if s.get(sp, {}).get("n"))
    return ""


def markdown(r: dict) -> str:
    L = [f"# WebHands eval: {r['model']['model']} (seed {r['seed']})", "",
         f"- endpoint: {r['model']['base_url']}, reasoning effort {r['model']['reasoning_effort']}, "
         f"temperature {r['model']['temperature']}, top_p {r['model']['top_p']}, max_tokens {r['model']['max_tokens']}",
         f"- wall time {r.get('wall_minutes')} min (budget {r['time_budget_min']} min); model calls "
         f"{r['usage']['calls']}, tokens in/out {r['usage']['tokens_in']:,}/{r['usage']['tokens_out']:,}",
         f"- invalid actions (no valid tool call after 1 retry): {r['invalid_actions']['invalid']}/"
         f"{r['invalid_actions']['steps']} = {pct(r['invalid_actions']['invalid_rate'])}; first-try invalid "
         f"{pct(r['invalid_actions']['first_try_invalid_rate'])}", ""]
    B = r["benchmarks"]
    L += ["| benchmark | metric | value | n | complete |", "|---|---|---|---|---|"]
    s = B.get("sites")
    if s and "success_rate" in s:
        L.append(f"| sites (capability test) | task success | {s['success_rate']} | {s['episodes']}/{s['planned']} | {s['complete']} |")
        L.append(f"| sites, held-out templates | task success | {s['heldout_success_rate']} | {s['heldout_episodes']} | {s['complete']} |")
        L.append(f"| sites, trained templates | task success | {s['trained_templates_success_rate']} | "
                 f"{s['episodes'] - s['heldout_episodes']} | {s['complete']} |")
    m = B.get("mind2web")
    if m and "all" in m:
        for sp in ("cross_task", "cross_website", "cross_domain"):
            x = m.get(sp)
            if x and x.get("n"):
                L.append(f"| Mind2Web {sp} | element acc / op F1 / step SR | {x['element_acc']} / {x['op_f1']} / "
                         f"{x['step_sr']} | {x['n']}/{x['planned']} | {x['complete']} |")
    w = B.get("miniwob")
    if w and "success_rate" in w:
        L.append(f"| MiniWoB++ ({w['tasks']} tasks) | success | {w['success_rate']} | {w['episodes']}/{w['planned']} | {w['complete']} |")
    L.append("")
    for b, x in B.items():
        if x.get("error") or x.get("skipped"):
            L.append(f"- **{b}**: {x.get('error') or x.get('skipped')}")
    if m and "all" in m:
        L += ["", "Mind2Web: gold element visible after conversion+pruning in "
              + ", ".join(f"{sp} {m[sp]['target_visible_rate']}%" for sp in ("cross_task", "cross_website", "cross_domain")
                          if m.get(sp, {}).get("n")) + "; step SR on visible-target steps: "
              + ", ".join(f"{sp} {m[sp]['visible_subset'].get('step_sr')}" for sp in ("cross_task", "cross_website",
                                                                                   "cross_domain") if m.get(sp, {}).get("n"))]
    if s and s.get("per_template"):
        L += ["", "Sites per template: " + ", ".join(f"{k} {v['success']} (n={v['n']})" for k, v in s["per_template"].items())]
    if w and "reference" in w:
        L += ["", f"MiniWoB reference: {w['reference']}."]
    L += ["", "Per-benchmark invalid-action rates: " + ", ".join(
        f"{b} {pct(x.get('invalid_rate') if b != 'mind2web' else (x.get('all') or {}).get('invalid_rate'))}"
        for b, x in B.items() if not x.get("error") and not x.get("skipped"))]
    return "\n".join(L) + "\n"


def pct(x) -> str:
    return "n/a" if x is None else f"{100 * x:.1f}%"


def write_summary(out: Path) -> None:
    """eval/results/summary.md: one row per model, mean +- std over its seeds."""
    by_model: dict[str, list[dict]] = {}
    for p in sorted(out.glob("*_seed*.json")):
        try:
            r = json.loads(p.read_text(encoding="utf-8"))
        except Exception:
            continue
        model = r.get("model") if isinstance(r, dict) else None
        if not isinstance(model, dict) or not isinstance(model.get("model"), str):
            continue  # General-skills reports store only the model ID, not a browser configuration.
        by_model.setdefault(model["model"], []).append(r)

    def ms(vals):
        vals = [v for v in vals if v is not None]
        if not vals:
            return "-"
        if len(vals) == 1:
            return f"{vals[0]:.1f}"
        return f"{statistics.mean(vals):.1f} ± {statistics.stdev(vals):.1f}"

    def get(r, *path):
        x = r.get("benchmarks", {})
        for k in path:
            x = (x or {}).get(k)
        return x

    L = ["# WebHands eval summary (mean ± std over seeds)", "",
         "| model | seeds | sites | sites held-out | M2W task SR | M2W website SR | M2W domain SR | M2W ele acc (all) | "
         "MiniWoB | invalid % |", "|---|---|---|---|---|---|---|---|---|---|"]
    for model, rs in by_model.items():
        L.append(f"| {model} | {','.join(str(r['seed']) for r in sorted(rs, key=lambda r: r['seed']))} | "
                 f"{ms([get(r, 'sites', 'success_rate') for r in rs])} | "
                 f"{ms([get(r, 'sites', 'heldout_success_rate') for r in rs])} | "
                 f"{ms([get(r, 'mind2web', 'cross_task', 'step_sr') for r in rs])} | "
                 f"{ms([get(r, 'mind2web', 'cross_website', 'step_sr') for r in rs])} | "
                 f"{ms([get(r, 'mind2web', 'cross_domain', 'step_sr') for r in rs])} | "
                 f"{ms([get(r, 'mind2web', 'all', 'element_acc') for r in rs])} | "
                 f"{ms([get(r, 'miniwob', 'success_rate') for r in rs])} | "
                 f"{ms([100 * r['invalid_actions']['invalid_rate'] if r.get('invalid_actions', {}).get('invalid_rate') is not None else None for r in rs])} |")
    L += ["", "Rows with partial benchmarks (time budget hit) are marked `complete: false` in the per-seed JSON."]
    (out / "summary.md").write_text("\n".join(L) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
