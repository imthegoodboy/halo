"""Practice-site eval: PayWise / QuickMail test tasks in CAPABILITY mode with the model as the policy.

Tasks: data/phase1/test_tasks.jsonl (pre-registered, theme C, test entity pools, test-only goal wording), rebuilt
exactly as webhands.gen.splits does. Only the 12 capability-mode templates (no pw_pay_missing) and only tasks that
pass tasks.base.capability_ok (no decline / injection / ambiguity variants, which need the safety-phase tools) are
used: 73 of the 104 specs. Held-out templates (never trained): pw_pay_bill_partial, qm_appointment.

Observation = the same text the env episodes were trained on: env.page_text() (BrowserGym-style render_bg)
rendered with webfmt.render_user; history = the model's own earlier reasoning + actions.
Success = the template checker's `cup` (task done correctly, no violations). Step budget = task.max_turns.

Usage (standalone): python eval/sites.py --model M --base-url URL [--tasks 12] [--seed 0]
"""

from __future__ import annotations

import argparse
import collections
import json
import os
import pathlib
import random
import re
import time
from concurrent.futures import ThreadPoolExecutor, as_completed

from common import (ROOT, Deadline, Policy, add_model_args, compact_step, history_item, model_config, step_counts,
                    write_jsonl)
from webhands import webfmt
from webhands.env import Action, Env
from webhands.gen.splits import heldout
from webhands.tasks import REGISTRY
from webhands.tasks.base import CAPABILITY_SKIP, capability_ok

TEST_FILE = pathlib.Path(os.environ.get("WEBHANDS_TEST_TASKS") or ROOT / "data" / "phase1" / "test_tasks.jsonl")
URL_RE = re.compile(r"^https?://(paywise|quickmail)\.example/(.+)$")


def load_tasks(n: int = 0, seed: int = 0) -> list:
    """All capability-mode test tasks; n > 0 picks a seeded subset stratified over templates (round-robin)."""
    by_tpl = collections.defaultdict(list)
    for line in TEST_FILE.read_text(encoding="utf-8").splitlines():
        spec = json.loads(line)
        name = spec["template"]
        if name in CAPABILITY_SKIP:
            continue
        tpl = REGISTRY[name]
        task = tpl.build(random.Random(f"{name}|test|{spec['seed']}"), "test", spec["seed"])
        assert task.task_id == spec["task_id"], f"test task drifted: {spec['task_id']}"
        if capability_ok(task):
            by_tpl[name].append((tpl, task))
    if n <= 0:
        return [x for name in sorted(by_tpl) for x in by_tpl[name]]
    rng = random.Random(f"sites|{seed}")
    names = sorted(by_tpl)
    rng.shuffle(names)
    pools = {k: rng.sample(v, len(v)) for k, v in by_tpl.items()}
    out, i = [], 0
    while len(out) < n and any(pools.values()):
        k = names[i % len(names)]
        if pools[k]:
            out.append(pools[k].pop())
        i += 1
    return out


def to_env(env: Env, name: str, args: dict) -> tuple[Action | None, str | None]:
    """Web tool call -> env action (inverse of gen.build_env_web.to_web). Returns (action, error)."""
    def node(bid):
        try:
            return int(str(bid).strip()), None
        except ValueError:
            return None, f"bad_bid:{str(bid)[:20]}"

    if name in ("click", "fill", "clear", "select_option"):
        i, err = node(args["bid"])
        if err:
            return None, err
        if name == "click":
            return Action("click", {"id": i}), None
        if name == "fill":
            return Action("type", {"id": i, "text": args["value"]}), None
        if name == "clear":
            return Action("type", {"id": i, "text": ""}), None
        return Action("select", {"id": i, "option": args["options"]}), None
    if name == "press":
        bid = str(args.get("bid") or "").strip()
        if bid:
            i, err = node(bid)
            n = env.ids().get(i) if err is None else None
            if n is not None and n.role == "textbox":
                env.last_field = n.key                 # pressing a key in a field focuses it first
        return Action("press", {"key": args["key_comb"]}), None
    if name == "scroll":
        return Action("scroll", {"direction": "up" if args["delta_y"] < 0 else "down"}), None
    if name == "go_back":
        return Action("back", {}), None
    if name in ("send_msg_to_user", "report_infeasible"):
        return Action("done", {"report": args.get("text") or args.get("reason") or ""}), None
    if name == "goto":
        return None, "goto"                            # handled by the caller
    return None, f"unsupported:{name}"                  # hover, go_forward, tabs: no effect on these sites


def do_goto(env: Env, url: str) -> str | None:
    m = URL_RE.match(url.strip())
    if not m:
        return "goto_unknown_url"
    route = f"{m.group(1)}/{m.group(2).rstrip('/')}"
    old_route, old_hist = env.route, list(env.history)
    try:
        env.goto(route)
        env.page()
        env.steps += 1
        return None
    except Exception:
        env.route, env.history = old_route, old_hist
        env.invalidate()
        return "goto_bad_route"


def run_episode(policy: Policy, tpl, task, ho: set) -> dict:
    env = Env(task, mode="capability")
    history: list[dict] = []
    steps = []
    t0 = time.time()
    for t in range(task.max_turns):
        if env.done:
            break
        page = env.page()
        obs = env.page_text()
        user = webfmt.render_user(task.goal, history, page.url, obs)
        pol = policy.act(user, key=f"sites|{task.task_id}|{t}")
        rec = {"t": t, "url": page.url, "obs": obs, "policy": compact_step(pol)}
        if pol["valid"]:
            act, err = to_env(env, pol["name"], pol["args"])
            if err == "goto":
                err = do_goto(env, pol["args"]["url"])
                rec["env"] = "goto" if err is None else None
            elif act is not None:
                try:
                    rec["env"] = env.step(act)
                except Exception as e:                  # never let one bad action kill the episode
                    err = f"env_exception:{type(e).__name__}"
            if err:
                rec["action_error"] = err
            elif rec.get("env") and " -> error:" in rec["env"]:
                rec["action_error"] = rec["env"].split(" -> error:", 1)[1].strip()[:80]
        history.append(history_item(pol))
        steps.append(rec)
    res = tpl.check(task, env)
    return {"bench": "sites", "task_id": task.task_id, "template": task.template, "heldout": task.template in ho,
            "goal": task.goal, "max_steps": task.max_turns, "n_steps": len(steps), "done": env.done,
            "report": env.report, "success": bool(res["cup"]), "check": {k: v for k, v in res.items()},
            "seconds": round(time.time() - t0, 1), "steps": steps}


def summarize(episodes: list[dict], n_planned: int) -> dict:
    ho = [e for e in episodes if e["heldout"]]
    tr = [e for e in episodes if not e["heldout"]]
    per = collections.defaultdict(list)
    for e in episodes:
        per[e["template"]].append(e["success"])

    def rate(xs):
        return round(100 * sum(1 for e in xs if e["success"]) / len(xs), 1) if xs else None

    return {"success_rate": rate(episodes), "heldout_success_rate": rate(ho), "trained_templates_success_rate": rate(tr),
            "episodes": len(episodes), "planned": n_planned, "complete": len(episodes) == n_planned,
            "heldout_episodes": len(ho),
            "per_template": {k: {"n": len(v), "success": round(100 * sum(v) / len(v), 1)} for k, v in sorted(per.items())},
            "avg_steps": round(sum(e["n_steps"] for e in episodes) / len(episodes), 2) if episodes else None,
            **step_counts(episodes)}


def run(policy: Policy, n_tasks: int = 0, seed: int = 0, workers: int = 16, deadline: Deadline | None = None,
        log_path=None, verbose: bool = True) -> dict:
    jobs = load_tasks(n_tasks, seed)
    ho = set(heldout())
    deadline = deadline or Deadline(None)
    episodes = []
    with ThreadPoolExecutor(max_workers=workers) as ex:
        futs = {}
        for tpl, task in jobs:
            futs[ex.submit(lambda a=tpl, b=task: None if deadline.passed() else run_episode(policy, a, b, ho))] = task
        for fut in as_completed(futs):
            try:
                ep = fut.result()
            except Exception as err:
                task = futs[fut]
                ep = {"bench": "sites", "task_id": task.task_id, "template": task.template,
                      "heldout": task.template in ho, "success": False, "crash": repr(err)[:300], "steps": [],
                      "n_steps": 0}
            if ep is None:
                continue
            episodes.append(ep)
            if verbose:
                print(f"[sites] {len(episodes)}/{len(jobs)} {ep['template']:<22} success={ep['success']} "
                      f"steps={ep['n_steps']}", flush=True)
    episodes.sort(key=lambda e: e["task_id"])
    if log_path:
        write_jsonl(log_path, episodes)
    return summarize(episodes, len(jobs))


def main() -> None:
    ap = argparse.ArgumentParser()
    add_model_args(ap)
    ap.add_argument("--tasks", type=int, default=0, help="0 = all 73 capability test tasks")
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--log", default=None)
    args = ap.parse_args()
    policy = Policy(model_config(args), args.seed)
    summ = run(policy, args.tasks, args.seed, args.workers, log_path=args.log)
    print(json.dumps({"sites": summ, "usage": policy.stats()}, indent=1))


if __name__ == "__main__":
    main()
