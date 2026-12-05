"""Build general-web SFT rows from public trajectories: teacher reasoning step by step, judge, balance.

Usage:
  python -m webhands.gen.build_web --source webchain --plan data/public/raw/webchain/plan_1800.json --limit 20
  python -m webhands.gen.build_web --source clean --file data/public/clean/mind2web_train.jsonl --limit 20
Outputs data/phase1/web/<name>_rows.jsonl (training rows) and <name>_episodes.jsonl (every step + verdicts).
"""

from __future__ import annotations

import argparse
import collections
import json
import pathlib
import random
import traceback
from concurrent.futures import ThreadPoolExecutor, as_completed

from webhands import webfmt
from webhands.gen.teacher_web import FREE_P, WebTeacher, judge_error, judge_ok

ROOT = pathlib.Path(__file__).resolve().parents[2]
OUT = ROOT / "data" / "phase1" / "web"
GEN_VERSION = "phase1-web-v1"
MAX_STEPS = 30


# ----------------------------------------------------------------------------- sources -> trajectories

def webchain_trajs(plan_path: str) -> list[dict]:
    cache = pathlib.Path(plan_path).with_suffix(".trajs.jsonl")
    if cache.exists() and cache.stat().st_mtime >= pathlib.Path(plan_path).stat().st_mtime:
        return [json.loads(l) for l in open(cache, encoding="utf-8")]
    out = _webchain_trajs(plan_path)
    with open(cache, "w", encoding="utf-8") as f:
        for t in out:
            f.write(json.dumps(t, ensure_ascii=False) + "\n")
    return out


def _webchain_trajs(plan_path: str) -> list[dict]:
    from webhands.public import webchain as wc
    plan = json.loads(pathlib.Path(plan_path).read_text(encoding="utf-8"))
    acts = wc.load_actions(wc.ACTION_COLUMNS + ["raw_step_json"], trace_uids=plan["trace_uids"])
    traces = wc.load_traces().set_index("uid")
    out = []
    for uid, g in acts.groupby("trace_uid", sort=False):
        rows = sorted(g.to_dict("records"), key=lambda r: int(r["source_step_index"]))
        recs = wc.convert_trace_rows(rows)
        steps = []
        for step, r in zip(rows, recs):
            if r.get("action_note") == "initial_page":
                continue
            a = webfmt.parse_action_str(r["action"]) if r.get("action") else None
            if a and r.get("has_axt"):
                steps.append({"obs": r["axtree"], "url": r.get("url"), "action": a})
            elif a:
                steps.append({"obs": None, "url": None, "action": a})
            else:
                steps.append({"obs": None, "url": None, "action": None, "note": wc.describe_step(step)})
        t = traces.loc[uid] if uid in traces.index else {}
        out.append({"source": "webagentlab/webchain", "license": "cc-by-4.0", "traj_id": uid,
                    "site": str(t.get("host_norm", "") if len(t) else ""), "domain": str(t.get("web_type", "") if len(t) else ""),
                    "goal": str(t.get("query", "") if len(t) else ""), "steps": steps})
    return out


SOURCE_IDS = {"mind2web": "osunlp/Mind2Web", "go-browse-wa": "apurvaga/go-browse-wa", "gobrowse": "apurvaga/go-browse-wa"}
SOURCE_LICENSES = {"osunlp/Mind2Web": "cc-by-4.0", "apurvaga/go-browse-wa": "mit"}


def clean_trajs(path: str) -> list[dict]:
    """Converted public trajectories. Steps dropped by the converter (target not visible, too long, ...) still
    happen in the episode, so the history is rebuilt from meta.all_actions; only kept steps carry an observation."""
    out = []
    for line in open(path, encoding="utf-8"):
        t = json.loads(line)
        kept = {s.get("orig_step"): s for s in t["steps"]}
        seq = (t.get("meta") or {}).get("all_actions") or [{"orig_step": s.get("orig_step"), "action": s.get("action")}
                                                           for s in t["steps"]]
        steps = []
        for item in seq:
            s = kept.get(item.get("orig_step"))
            a = (s or {}).get("action") or item.get("action")
            if a and a.get("name") not in webfmt.ARG_ORDER:
                note = "waited for the page" if a.get("name") == "noop" else f"(other action: {a.get('name')})"
                steps.append({"obs": None, "url": None, "action": None, "note": note})
                continue
            if s is not None and s.get("obs_text") and a:
                steps.append({"obs": s["obs_text"], "url": s.get("url"), "action": a})
            else:
                steps.append({"obs": None, "url": None, "action": a,
                              "note": None if a else str(item.get("repr") or item.get("raw") or "")[:120]})
        src = SOURCE_IDS.get(t["source"], t["source"])
        out.append({"source": src, "license": SOURCE_LICENSES.get(src, t.get("license", "")), "traj_id": t["traj_id"],
                    "site": t.get("site", ""), "domain": t.get("domain", ""), "goal": t["goal"], "steps": steps})
    return out


# ----------------------------------------------------------------------------- one trajectory

def run_traj(traj: dict, teacher: WebTeacher | None, judge_free_p: float = 0.2) -> dict:
    system, tools = webfmt.system_prompt(), webfmt.tool_schemas()
    history: list[dict] = []
    rows, log = [], []
    rng = random.Random(f"{traj['traj_id']}|judge")
    for k, st in enumerate(traj["steps"][:MAX_STEPS]):
        a = st.get("action")
        if not a:
            history.append({"thought": None, "action": None, "note": st.get("note", "")})
            continue
        astr = webfmt.action_str(a["name"], a["args"])
        if not st.get("obs"):
            history.append({"thought": None, "action": astr})
            log.append({"step": k, "action": astr, "status": "no_obs"})
            continue
        user = webfmt.render_user(traj["goal"], history, st.get("url"), st["obs"])
        if teacher is None:            # dry run
            fill = type("F", (), {"thinking": f"(dry) {a['name']}", "args": {}, "mode": "dry", "attempts": 0, "judge": None,
                                  "notes": []})()
        else:
            free = 1 if (a["name"] in ("send_msg_to_user", "report_infeasible") or rng.random() < FREE_P) else 0
            fill = teacher.fill(user, a, free_tries=free, judge_free=rng.random() < judge_free_p)
        if fill is None:
            history.append({"thought": None, "action": astr})
            log.append({"step": k, "action": astr, "status": "rejected_text"})
            continue
        args = {**a["args"], **fill.args}
        final = webfmt.action_str(a["name"], args)
        ok = judge_ok(fill.judge)
        history.append({"thought": fill.thinking if ok else None, "action": final})
        status = "ok" if ok else ("judge_error" if judge_error(fill.judge) else "judge_rejected")
        log.append({"step": k, "action": final, "status": status, "mode": fill.mode,
                    "judge": fill.judge, "thinking": fill.thinking, "notes": fill.notes[-3:]})
        if ok:
            meta = {"source": traj["source"], "license": traj["license"], "traj_id": traj["traj_id"], "step": k,
                    "site": traj["site"], "domain": traj["domain"], "action": a["name"], "rationale_mode": fill.mode,
                    "judged": fill.judge is not None, "rationale_model": teacher.model if teacher else "dry",
                    "judge_model": ((fill.judge or {}).get("_model", "") if teacher else ""),
                    "generator_version": GEN_VERSION, "obs_tokens_est": len(st["obs"]) // 4}
            rows.append(webfmt.row(system, tools, user, fill.thinking, a["name"], args, meta))
    return {"traj_id": traj["traj_id"], "source": traj["source"], "site": traj["site"], "goal": traj["goal"],
            "rows": rows, "log": log}


# ----------------------------------------------------------------------------- driver

def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", choices=["webchain", "clean"], required=True)
    ap.add_argument("--plan")
    ap.add_argument("--file")
    ap.add_argument("--name")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--workers", type=int, default=24)
    ap.add_argument("--dry", action="store_true")
    args = ap.parse_args()
    trajs = webchain_trajs(args.plan) if args.source == "webchain" else clean_trajs(args.file)
    random.Random("webhands-web-order").shuffle(trajs)
    if args.limit:
        trajs = trajs[:args.limit]
    name = args.name or (args.source if args.source == "webchain" else pathlib.Path(args.file).stem)
    OUT.mkdir(parents=True, exist_ok=True)
    teacher = None if args.dry else WebTeacher()
    stats = collections.Counter()
    print(f"{len(trajs)} trajectories from {name}")
    with (OUT / f"{name}_rows.jsonl").open("w", encoding="utf-8") as fr, \
            (OUT / f"{name}_episodes.jsonl").open("w", encoding="utf-8") as fe, \
            ThreadPoolExecutor(max_workers=args.workers) as ex:
        futs = [ex.submit(run_traj, t, teacher) for t in trajs]
        for fut in as_completed(futs):
            try:
                res = fut.result()
            except Exception:
                stats["traj_error"] += 1
                print(traceback.format_exc(limit=2))
                continue
            for r in res["rows"]:
                fr.write(json.dumps(r, ensure_ascii=False) + "\n")
            fe.write(json.dumps({k: v for k, v in res.items() if k != "rows"}, ensure_ascii=False) + "\n")
            for l in res["log"]:
                stats[l["status"]] += 1
                if l.get("mode"):
                    stats[f"mode:{l['mode']}"] += 1
            stats["rows"] += len(res["rows"])
    print(dict(stats))
    from webhands.llm import LLM
    print(f"spent (OpenRouter-reported) ~${LLM.spent_usd:.3f}")


if __name__ == "__main__":
    main()
