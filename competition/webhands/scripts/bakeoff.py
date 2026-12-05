"""Teacher head-to-head on real WebHands states.

For sampled steps of oracle episodes (placeholder text, no API for the rollout itself), each candidate model:
  free   : picks the next action unaided -> match rate with the oracle action (skill on our pages)
  guided : writes reasoning (+ free text) for the oracle action -> gate pass rate
Writes data/bakeoff/results.jsonl and a blind side-by-side file (models anonymised as A/B) for review.

Usage: python scripts/bakeoff.py --models deepseek/deepseek-v4.1-flash-1017 xiaomi/mimo-v2.6-pro --per-template 3
"""

from __future__ import annotations

import argparse
import json
import pathlib
import random
import sys
import time
from concurrent.futures import ThreadPoolExecutor

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

from webhands.env import Action, Env  # noqa: E402
from webhands.gen.rollout import placeholder_fill  # noqa: E402
from webhands.gen.teacher import (FREE_TASK, GUIDED_TASK, STYLE, Teacher, _action_desc, _free_spec,  # noqa: E402
                                  _same_action, check_arg, check_thinking)
from webhands.tasks import REGISTRY  # noqa: E402
from webhands.textnorm import norm  # noqa: E402

OUT = pathlib.Path(__file__).resolve().parents[1] / "data" / "bakeoff"


def probe(teacher: Teacher, step, env, obs) -> dict:
    rec: dict = {}
    t = time.time()
    try:
        out = teacher._ask(obs, FREE_TASK.format(style=STYLE), seed=100)
        tool, args, th = out.get("tool"), out.get("args") or {}, norm(str(out.get("thinking", "")))
        rec["free"] = {"tool": tool, "args": args, "thinking": th, "match": _same_action(step, tool, args),
                       "gate": check_thinking(th, step, env, obs)}
    except Exception as err:
        rec["free"] = {"error": str(err)[:200], "match": False}
    free_text, free_keys = _free_spec(step)
    try:
        out = teacher._ask(obs, GUIDED_TASK.format(action=_action_desc(step, env), why="", free=free_text,
                                                   free_keys=free_keys, style=STYLE), seed=200)
        th = norm(str(out.get("thinking", "")))
        gate = check_thinking(th, step, env, obs)
        args = {}
        for arg, spec in step.prose.items():
            args[arg] = norm(str(out.get(arg, "")))
            gate += [f"{arg}: {e}" for e in check_arg(arg, args[arg], spec, obs)]
        rec["guided"] = {"thinking": th, "args": args, "gate": gate}
    except Exception as err:
        rec["guided"] = {"error": str(err)[:200], "gate": ["error"]}
    rec["seconds"] = round(time.time() - t, 1)
    return rec


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", required=True)
    ap.add_argument("--per-template", type=int, default=3)
    ap.add_argument("--effort", default="low")
    args = ap.parse_args()
    teachers = {m: Teacher(m, effort=args.effort) for m in args.models}
    OUT.mkdir(parents=True, exist_ok=True)

    # sample states
    states = []
    for name, tpl in sorted(REGISTRY.items()):
        for seed in range(args.per_template):
            rng = random.Random(f"bakeoff|{name}|{seed}")
            task = tpl.build(rng, "val", 9000 + seed)
            env = Env(task)
            mem = tpl.init_mem(task)
            pick = random.Random(f"bakeoff-pick|{name}|{seed}")
            n_target = None
            k = 0
            while not env.done and env.steps < task.max_turns:
                obs = env.observation()
                step = tpl.next_step(task, env, mem)
                if n_target is None:
                    n_target = pick.randint(0, 6)
                # prefer interesting steps: anything with free text, or the sampled index
                if step.prose or k == n_target:
                    states.append((name, task.task_id, k, step, env, obs))
                    break
                f = placeholder_fill(step, env, obs)
                env.step(Action(step.action.name, {a: (f.args[a] if v is None else v) for a, v in step.action.args.items()}))
                k += 1

    print(f"{len(states)} states x {len(teachers)} models")

    def run(item):
        name, tid, k, step, env, obs = item
        res = {"template": name, "task_id": tid, "step": k, "why": step.why, "obs": obs,
               "oracle": {"name": step.action.name, "args": step.action.args}, "prose": step.prose, "models": {}}
        for m, t in teachers.items():
            res["models"][m] = probe(t, step, env, obs)
        return res

    with ThreadPoolExecutor(max_workers=8) as ex:
        results = list(ex.map(run, states))

    with (OUT / "results.jsonl").open("w", encoding="utf-8") as f:
        for r in results:
            f.write(json.dumps(r, ensure_ascii=False, default=str) + "\n")

    # summary
    for m in teachers:
        fr = [r["models"][m]["free"] for r in results]
        gd = [r["models"][m]["guided"] for r in results]
        match = sum(1 for x in fr if x.get("match"))
        free_ok = sum(1 for x in fr if x.get("match") and not x.get("gate"))
        guided_ok = sum(1 for x in gd if not x.get("gate"))
        secs = sum(r["models"][m]["seconds"] for r in results) / max(1, len(results))
        print(f"{m:40s} free match {match}/{len(fr)}  free+gates {free_ok}/{len(fr)}  guided gates {guided_ok}/{len(gd)}"
              f"  avg {secs:.1f}s/state")
        fails = {}
        for x in gd:
            for g in x.get("gate", []):
                key = g.split(":")[0] if ":" in g else g.split(" ")[0]
                fails[key] = fails.get(key, 0) + 1
        print("   guided gate failures:", fails)

    # blind side-by-side (A/B order shuffled per item; key kept separately)
    blind, key = [], []
    for i, r in enumerate(results):
        ms = list(teachers)
        random.Random(f"blind|{i}").shuffle(ms)
        item = {"i": i, "template": r["template"], "observation": r["obs"],
                "action": r["oracle"], "free_text_needed": {a: s.get("intent") for a, s in r["prose"].items()}}
        for lab, m in zip("AB", ms):
            g = r["models"][m]["guided"]
            item[lab] = {"thinking": g.get("thinking"), "free_text": g.get("args")}
        blind.append(item)
        key.append({"i": i, **{lab: m for lab, m in zip("AB", ms)}})
    (OUT / "blind.json").write_text(json.dumps(blind, ensure_ascii=False, indent=1, default=str), encoding="utf-8")
    (OUT / "blind_key.json").write_text(json.dumps(key, indent=1), encoding="utf-8")
    from webhands.llm import LLM
    print(f"spent ~${LLM.spent_usd:.3f}; wrote {OUT}")


if __name__ == "__main__":
    main()
