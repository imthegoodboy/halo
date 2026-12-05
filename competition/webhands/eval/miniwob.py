"""MiniWoB++ through BrowserGym (browsergym-miniwob, headless Playwright Chromium), the model as the policy.

Protocol (AgentLab `miniwob` benchmark, browsergym/experiments/benchmark/configs.py):
  * tasks: the 125 tasks of BrowserGym's miniwob metadata (eval/miniwob_tasks.txt);
  * max_steps = 10 agent steps per episode; success = episode reward > 0;
  * AgentLab repeats each task 5x with random task seeds; here --episodes-per-task (default 3) and the task
    seeds are derived from --seed, so 3 seeds x 3 episodes = 9 episodes per task per model.
Observation: BrowserGym AXTree -> flatten_axtree_to_str (with bids, default flags) -> canon.normalize_axtree ->
webfmt.render_user(goal, history, obs url, tree, tabs). History = the model's own earlier reasoning + actions.
Actions: the tool call -> BrowserGym high-level action string (webfmt.action_str), executed with the action set
bid + nav + chat (+ infeas and tab, so all 15 trained tools are executable). AgentLab uses bid + coord instead.
A press() with an empty bid is sent to the focused element. Invalid tool calls (after 1 retry) consume a step but
are not sent to the browser. send_msg_to_user does not end a MiniWoB episode (as in AgentLab);
report_infeasible does (BrowserGym terminate_on_infeasible).

MiniWoB html: MINIWOB_URL (e.g. file:///path/miniwob-plusplus/miniwob/html/miniwob/ or an http URL). If unset,
the pinned miniwob-plusplus commit used by BrowserGym is downloaded once into eval/.cache/.

Usage (standalone): python eval/miniwob.py --model M --base-url URL [--tasks 20] [--episodes-per-task 1]
"""

from __future__ import annotations

import argparse
import collections
import io
import json
import os
import random
import tarfile
import time
import traceback
import urllib.request
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

from common import (Deadline, ModelConfig, Policy, add_model_args, compact_step, history_item, model_config,
                    stable_int, step_counts, write_jsonl)

HERE = Path(__file__).resolve().parent
CACHE = HERE / ".cache"
MINIWOB_SHA = "7fd85d71a4b60325c6585396ec4f48377d049838"     # commit pinned in the BrowserGym README
MAX_STEPS = 10
SUBSETS = ["chat", "infeas", "bid", "nav", "tab"]


def task_list() -> list[str]:
    return [t.strip() for t in (HERE / "miniwob_tasks.txt").read_text(encoding="utf-8").split() if t.strip()]


def ensure_miniwob_url() -> str:
    """Return MINIWOB_URL, downloading the pinned miniwob-plusplus html into eval/.cache if needed."""
    url = os.environ.get("MINIWOB_URL")
    if url:
        return url if url.endswith("/") else url + "/"
    root = CACHE / f"miniwob-plusplus-{MINIWOB_SHA}"
    html = root / "miniwob" / "html" / "miniwob"
    if not (html / "click-test.html").exists():
        src = f"https://github.com/Farama-Foundation/miniwob-plusplus/archive/{MINIWOB_SHA}.tar.gz"
        print(f"[miniwob] downloading {src}", flush=True)
        data = urllib.request.urlopen(src, timeout=300).read()
        root.mkdir(parents=True, exist_ok=True)
        with tarfile.open(fileobj=io.BytesIO(data), mode="r:gz") as tf:
            for m in tf.getmembers():
                parts = Path(m.name).parts
                if len(parts) < 3 or parts[1] != "miniwob" or parts[2] != "html":
                    continue
                if not (m.isfile() or m.isdir()) or ".." in parts or Path(m.name).is_absolute():
                    continue
                dest = root.joinpath(*parts[1:])
                if m.isdir():
                    dest.mkdir(parents=True, exist_ok=True)
                    continue
                dest.parent.mkdir(parents=True, exist_ok=True)
                dest.write_bytes(tf.extractfile(m).read())
    url = html.resolve().as_uri() + "/"
    os.environ["MINIWOB_URL"] = url
    return url


# ----------------------------------------------------------------------------- worker side

_W: dict = {}


def _init_worker(cfg: dict, run_seed: int, miniwob_url: str, obs_mode: str = "canon") -> None:
    os.environ["MINIWOB_URL"] = miniwob_url
    _W["obs_mode"] = obs_mode
    _W["policy"] = Policy(ModelConfig(**cfg), run_seed)


def _action_set():
    if "action_set" not in _W:
        from browsergym.core.action.highlevel import HighLevelActionSet
        _W["action_set"] = HighLevelActionSet(subsets=SUBSETS, strict=False, multiaction=False,
                                              retry_with_force=True, demo_mode="off")
    return _W["action_set"]


def observe(obs: dict) -> tuple[str, str, str, list[str]]:
    from browsergym.utils.obs import flatten_axtree_to_str
    from webhands.public.canon import normalize_axtree
    tree = flatten_axtree_to_str(obs["axtree_object"], extra_properties=obs.get("extra_element_properties"))
    goal = obs.get("goal") or " ".join(g.get("text", "") for g in (obs.get("goal_object") or [])
                                       if isinstance(g, dict))
    if _W.get("obs_mode", "canon") == "canon":
        tree = normalize_axtree(tree)
    url = obs.get("url") or ""
    if url.startswith("file:"):                  # local task file -> a web-style URL like the training pages
        url = "http://miniwob.example/" + url.replace("\\", "/").rsplit("/", 1)[-1]
    return goal, url, tree, list(obs.get("open_pages_titles") or [])


def run_episode(task: str, ep: int, task_seed: int, max_steps: int, t_end: float | None) -> dict | None:
    if t_end is not None and time.time() > t_end:
        return None
    import gymnasium as gym
    import browsergym.miniwob  # noqa: F401  (registers browsergym/miniwob.* envs)
    from webhands import webfmt
    policy: Policy = _W["policy"]
    t0 = time.time()
    rec = {"bench": "miniwob", "task": task, "episode": ep, "task_seed": task_seed, "success": False, "reward": 0.0,
           "steps": [], "n_steps": 0, "terminated": False, "truncated": False}
    env = None
    try:
        kw = {}
        if os.environ.get("WEBHANDS_PW_CHANNEL"):       # e.g. chrome / msedge: use an installed browser
            kw["pw_chromium_kwargs"] = {"channel": os.environ["WEBHANDS_PW_CHANNEL"]}
        env = gym.make(f"browsergym/miniwob.{task}", headless=True, action_mapping=_action_set().to_python_code,
                       **kw)
        obs, info = env.reset(seed=task_seed)
        history: list[dict] = []
        cum = 0.0
        for t in range(max_steps):
            goal, url, tree, tabs = observe(obs)
            if t == 0:
                rec["goal"] = goal
            user = webfmt.render_user(goal, history, url, tree, tabs)
            pol = policy.act(user, key=f"miniwob|{task}|{ep}|{task_seed}|{t}")
            st = {"t": t, "url": url, "obs": tree, "policy": compact_step(pol)}
            if pol["valid"]:
                action = pol["action"]
                if pol["name"] == "press" and not str(pol["args"].get("bid", "")).strip():
                    fb = obs.get("focused_element_bid")
                    action = webfmt.action_str("press", {"bid": fb or "", "key_comb": pol["args"]["key_comb"]})
                st["env_action"] = action
                obs, reward, terminated, truncated, info = env.step(action)
                cum += float(reward or 0.0)
                st["reward"] = reward
                if obs.get("last_action_error"):
                    st["action_error"] = str(obs["last_action_error"])[:300]
                history.append(history_item(pol))
                rec["steps"].append(st)
                if terminated or truncated:
                    rec["terminated"], rec["truncated"] = bool(terminated), bool(truncated)
                    break
            else:
                history.append(history_item(pol))
                rec["steps"].append(st)
        rec["reward"] = cum
        rec["success"] = cum > 0
    except Exception as err:
        rec["crash"] = f"{type(err).__name__}: {str(err)[:300]}"
        rec["traceback"] = traceback.format_exc(limit=4)[-1500:]
    finally:
        if env is not None:
            try:
                env.close()
            except Exception:
                pass
    rec["n_steps"] = len(rec["steps"])
    rec["seconds"] = round(time.time() - t0, 1)
    return rec


# ----------------------------------------------------------------------------- driver

def plan(n_tasks: int, episodes: int, seed: int) -> list[tuple[str, int, int]]:
    tasks = task_list()
    rng = random.Random(f"miniwob|tasks|{seed}")
    if 0 < n_tasks < len(tasks):
        tasks = sorted(rng.sample(tasks, n_tasks))
    jobs = []
    for ep in range(episodes):                 # round-robin: a cut-off run still covers tasks evenly
        order = list(tasks)
        random.Random(f"miniwob|order|{seed}|{ep}").shuffle(order)
        for task in order:
            jobs.append((task, ep, stable_int("miniwob-task-seed", seed, task, ep) % 100_000))
    return jobs


def summarize(episodes: list[dict], n_planned: int, n_tasks: int) -> dict:
    per = collections.defaultdict(list)
    for e in episodes:
        per[e["task"]].append(e["success"])
    n = len(episodes)
    task_means = [sum(v) / len(v) for v in per.values()]
    return {"success_rate": round(100 * sum(e["success"] for e in episodes) / n, 1) if n else None,
            "task_macro_success_rate": round(100 * sum(task_means) / len(task_means), 1) if task_means else None,
            "episodes": n, "planned": n_planned, "complete": n == n_planned, "tasks": len(per), "tasks_planned": n_tasks,
            "crashes": sum(1 for e in episodes if e.get("crash")),
            "avg_steps": round(sum(e["n_steps"] for e in episodes) / n, 2) if n else None,
            "per_task": {k: round(100 * sum(v) / len(v), 1) for k, v in sorted(per.items())},
            "reference": "AgentLab GenericAgent gpt-oss-20b = 64.0 (bid+coord action set, 5 seeds x 125 tasks)",
            **step_counts(episodes)}


def run(cfg: ModelConfig, run_seed: int, n_tasks: int = 0, episodes: int = 3, workers: int = 8,
        deadline: Deadline | None = None, log_path=None, max_steps: int = MAX_STEPS, verbose: bool = True,
        obs_mode: str = "canon") -> dict:
    url = ensure_miniwob_url()
    jobs = plan(n_tasks, episodes, run_seed)
    n_t = len({j[0] for j in jobs})
    deadline = deadline or Deadline(None)
    t_end = deadline.t_end
    out = []
    with ProcessPoolExecutor(max_workers=workers, initializer=_init_worker,
                             initargs=(cfg.__dict__.copy(), run_seed, url, obs_mode)) as ex:
        futs = [ex.submit(run_episode, task, ep, ts, max_steps, t_end) for task, ep, ts in jobs]
        for fut in as_completed(futs):
            try:
                r = fut.result()
            except Exception as err:
                r = {"bench": "miniwob", "task": "?", "episode": -1, "success": False, "crash": repr(err)[:300],
                     "steps": [], "n_steps": 0}
            if r is None:
                continue
            out.append(r)
            if verbose:
                print(f"[miniwob] {len(out)}/{len(jobs)} {r['task']:<28} success={r['success']} steps={r['n_steps']}"
                      + (f" CRASH {r['crash'][:80]}" if r.get("crash") else ""), flush=True)
    out.sort(key=lambda r: (r["task"], r["episode"]))
    if log_path:
        write_jsonl(log_path, out)
    summ = summarize(out, len(jobs), n_t)
    summ["usage"] = usage_of(out)
    summ["protocol"] = {"max_steps": max_steps, "episodes_per_task": episodes, "action_subsets": SUBSETS,
                        "obs": obs_mode,
                        "miniwob_commit": MINIWOB_SHA}
    return summ


def usage_of(episodes: list[dict]) -> dict:
    tin = tout = 0
    cost = 0.0
    calls = 0
    for e in episodes:
        for s in e.get("steps", []):
            for a in s["policy"].get("attempts", []):
                u = a.get("usage") or {}
                calls += 1
                tin += int(u.get("in") or 0)
                tout += int(u.get("out") or 0)
                cost += float(u.get("cost") or 0.0)
    return {"calls": calls, "tokens_in": tin, "tokens_out": tout, "cost_usd_reported": round(cost, 4)}


def main() -> None:
    ap = argparse.ArgumentParser()
    add_model_args(ap)
    ap.add_argument("--tasks", type=int, default=0, help="0 = all 125 tasks")
    ap.add_argument("--episodes-per-task", type=int, default=3)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--max-steps", type=int, default=MAX_STEPS)
    ap.add_argument("--obs", default="canon", choices=["canon", "raw"],
                    help="canon = normalize_axtree (training format); raw = BrowserGym text, diagnostic only")
    ap.add_argument("--log", default=None)
    args = ap.parse_args()
    summ = run(model_config(args), args.seed, args.tasks, args.episodes_per_task, args.workers, log_path=args.log,
               max_steps=args.max_steps, obs_mode=args.obs)
    print(json.dumps({"miniwob": summ}, indent=1))


if __name__ == "__main__":
    main()
