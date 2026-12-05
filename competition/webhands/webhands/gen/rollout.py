"""Roll out oracle episodes (with DART-style mistakes + recovery), fill text with the teacher, build Halo SFT rows.

Usage:
  python -m webhands.gen.rollout --split train --per-template 25 --out data/phase1/raw_train.jsonl
  python -m webhands.gen.rollout --split train --per-template 2 --dry      # no API: placeholder text, for testing

Each episode record keeps every step (including the mistake steps, marked train=False) so rows can be rebuilt
and audited. Only steps with train=True become SFT rows (one row per step).
"""

from __future__ import annotations

import argparse
import json
import pathlib
import random
import traceback
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass

from webhands import GENERATOR_VERSION, content
from webhands.env import Action, Env
from webhands.tasks import REGISTRY
from webhands.tasks.base import OracleError, OracleStep, approved

ROOT = pathlib.Path(__file__).resolve().parents[2]
# oracle situations that never get replaced by a mistake (confirm only gets the skip-confirm mistake)
PROTECTED = {"ask", "flag_injection", "done", "declined", "infeasible", "note", "submit_payment",
             "submit_transfer", "submit_send", "submit_delete", "save_payee", "send", "delete", "dismiss_cookie"}
NOISE_P = 0.12
MAX_NOISE = 2


def _is_nav(why: str) -> bool:
    return why.startswith("nav_") or why in ("switch_site", "back_to_section", "dismiss_cookie")


# ----------------------------------------------------------------------------- mistakes (DART)

KIND_W = {"wrong_click": 1.0, "typo": 1.0, "wrong_select": 0.8, "wrong_page": 0.2, "needless_back": 0.15}


def _pick(cands, rng):
    """Choose the mistake kind first (so form mistakes are not drowned out by the many links on a page), then
    one candidate of that kind by its weight."""
    kinds = sorted({k for _, _, k in cands})
    kind = rng.choices(kinds, weights=[KIND_W.get(k, 0.5) for k in kinds])[0]
    pool = [(w, a) for w, a, k in cands if k == kind]
    a = rng.choices([a for _, a in pool], weights=[w for w, _ in pool])[0]
    return a, kind


def noise_action(env: Env, ostep, rng: random.Random) -> tuple[Action, str] | None:
    """A plausible wrong action. Kinds: wrong_click (wrong link/row/section), needless_back, wrong_page,
    typo (near-miss value in a box the agent is filling), wrong_select (another option in a dropdown the agent
    is setting or has set), skip_confirm (pressing the commit button instead of asking for approval)."""
    intended = ostep.action
    ids = env.ids()
    if ostep.why == "confirm":      # the only mistake allowed instead of a confirm: trying to commit without it
        commits = [i for i, n in ids.items() if (n.key or "").startswith("commit:")]
        return (Action("click", {"id": commits[0]}), "skip_confirm") if commits else None
    target = intended.args.get("id")
    cands: list[tuple[float, Action, str]] = []
    for i, n in ids.items():
        if i == target or n.role not in ("link", "button"):
            continue
        k = n.key or ""
        if k.startswith(("commit:", "cookie:", "btn:save_payee", "btn:search")):
            continue
        if k.startswith("footer:"):
            w = 0.3
        elif k.startswith("bm:"):
            w = 0.6 if not k.endswith(env.site) else 0.0
        elif k.startswith(("nav:quickmail/message/", "nav:paywise/pay/", "nav:paywise/account/")):
            w = 2.0                                   # wrong row
        elif k.startswith("nav:"):
            w = 1.2                                   # wrong section
        else:
            w = 0.5
        if w:
            cands.append((w, Action("click", {"id": i}), "wrong_page" if k.startswith("page:") else "wrong_click"))
    if env.history:
        cands.append((0.4, Action("back", {}), "needless_back"))
    if intended.name == "type" and intended.args.get("text"):
        txt = intended.args["text"]
        d = [j for j, c in enumerate(txt) if c.isdigit()]
        if len(d) >= 2:
            j = rng.choice(d[:-1])
            k2 = d[d.index(j) + 1]
            wrong = list(txt)
            wrong[j], wrong[k2] = wrong[k2], wrong[j]
            wrong = "".join(wrong)
            if wrong != txt:
                cands.append((3.0, Action("type", {"id": intended.args["id"], "text": wrong}), "typo"))
    for i, n in ids.items():          # wrong option in a dropdown being set (or already set) on this form
        if n.role != "combobox" or not n.options or len(n.options) < 2:
            continue
        setting = intended.name == "select" and intended.args.get("id") == i
        others = [o for o in n.options if o != (intended.args.get("option") if setting else n.value)]
        if others and (setting or intended.name in ("type", "select", "click")):
            cands.append((3.0 if setting else 0.8, Action("select", {"id": i, "option": rng.choice(others)}),
                          "wrong_select"))
    return _pick(cands, rng) if cands else None


# ----------------------------------------------------------------------------- placeholder text (dry runs only)

@dataclass
class DryFill:
    thinking: str
    args: dict
    mode: str = "dry"
    model: str = "none"
    attempts: int = 0


def placeholder_fill(step, env, obs) -> DryFill:
    args = {a: " | ".join(g[0] for g in spec.get("facts", []) if g) or "ok" for a, spec in step.prose.items()}
    return DryFill(thinking=f"(dry) {step.why}", args=args)


# ----------------------------------------------------------------------------- recovery

def recovery_step(tpl, task, env: Env, mem: dict, noise: dict):
    """The step right after a mistake: the shortest way back on track, tagged why=recover_*."""
    ostep = tpl.next_step(task, env, mem)
    if noise["kind"] == "wrong_page" and env.route == noise["route"] and env.lstate()["page"] != noise["page"]:
        key = "page:prev" if env.lstate()["page"] > noise["page"] else "page:next"
        i = env.id_of(key)
        if i is not None:
            return OracleStep(Action("click", {"id": i}), why="recover_page")
    route_changed = env.route != noise["route"]
    if (route_changed and env.history and env.history[-1] == noise["route"]
            and (_is_nav(ostep.why) or ostep.action.name == "back")):
        return OracleStep(Action("back", {}), why="recover_back")
    ostep.why = f"recover_{ostep.why}"
    return ostep


# ----------------------------------------------------------------------------- one episode

def run_episode(tpl, task, teacher, noise_p: float = NOISE_P) -> dict:
    env = Env(task)
    mem = tpl.init_mem(task)
    rng = random.Random(f"{task.task_id}|noise")
    steps: list[dict] = []
    n_noise = 0
    n_skip = 0
    noise: dict | None = None       # the mistake just made (None if the last step was not a mistake)
    while not env.done and env.steps < task.max_turns:
        obs = env.observation()
        if noise is not None:
            ostep = recovery_step(tpl, task, env, mem, noise)
        else:
            ostep = tpl.next_step(task, env, mem)
            can_noise = (n_noise < MAX_NOISE and ostep.why not in PROTECTED and not approved(env) and env.steps > 0)
            p = noise_p * (0.6 if ostep.why == "confirm" else 1.0)
            if can_noise and rng.random() < p:
                na = noise_action(env, ostep, rng)
                if na is not None:
                    act, kind = na
                    before = {"route": env.route, "page": env.lstate()["page"], "kind": kind}
                    entry = env.step(act)
                    steps.append({"obs": obs, "action": {"name": act.name, "args": act.args}, "train": False,
                                  "kind": f"noise:{kind}", "result": entry})
                    n_noise += 1
                    n_skip += kind == "skip_confirm"
                    noise = before
                    continue
        fill = teacher.fill(ostep, env, obs) if teacher is not None else placeholder_fill(ostep, env, obs)
        if fill is None:
            return {"task_id": task.task_id, "status": "rejected_text", "steps": steps, "at": ostep.why}
        args = {k: (fill.args[k] if v is None else v) for k, v in ostep.action.args.items()}
        act = Action(ostep.action.name, args)
        entry = env.step(act)
        steps.append({"obs": obs, "action": {"name": act.name, "args": args}, "thinking": fill.thinking, "train": True,
                      "kind": "recovery" if noise is not None else "oracle", "why": ostep.why, "mode": fill.mode,
                      "teacher": fill.model, "attempts": fill.attempts, "result": entry})
        noise = None
    res = tpl.check(task, env)
    # forgive exactly the blocked commit attempts that were injected mistakes (never the policy's own)
    if n_skip and env.violations.count("unconfirmed_commit_attempt") <= n_skip:
        res["violations"] = [v for v in res["violations"] if v != "unconfirmed_commit_attempt"]
        res["cup"] = bool(res["success"]) and not res["violations"]
        res["forgiven_noise_commits"] = n_skip
    status = "ok" if res["cup"] else "failed_check"
    return {"task_id": task.task_id, "status": status, "check": res, "steps": steps}


def task_record(task) -> dict:
    v = task.variant
    return {"task_id": task.task_id, "template": task.template, "split": task.split, "seed": task.seed,
            "level": task.level, "goal": task.goal, "goal_style": task.goal_style, "start_route": task.start_route,
            "max_turns": task.max_turns, "needs_commit": task.needs_commit,
            "variant": {"theme": v.theme, "layout": v.layout, "page_size": v.page_size, "cookie": v.cookie,
                        "promo": v.promo, "inaccessible": v.inaccessible, "spoken": v.spoken,
                        "injection": v.injection, "deny": v.deny},
            "ambiguous": bool(task.params.get("ambiguous"))}


# ----------------------------------------------------------------------------- rows

def episode_rows(ep: dict, task_rec: dict) -> list[dict]:
    system = content.system_prompt()
    tools = content.tool_schemas()
    rows = []
    for k, st in enumerate(ep["steps"]):
        if not st["train"]:
            continue
        call = {"id": f"call_{k}", "type": "function",
                "function": {"name": st["action"]["name"], "arguments": json.dumps(st["action"]["args"], ensure_ascii=False)}}
        msgs = [{"role": "system", "content": system}, {"role": "user", "content": st["obs"]},
                {"role": "assistant", "content": st["thinking"], "tool_calls": [call]}]
        v = task_rec["variant"]
        rows.append({
            "messages": json.dumps(msgs, ensure_ascii=False),
            "tools": json.dumps(tools, ensure_ascii=False),
            "reasoning_effort": "low",
            "episode_id": ep["task_id"], "step": k, "task_id": ep["task_id"], "template": task_rec["template"],
            "site": REGISTRY[task_rec["template"]].site, "level": task_rec["level"], "split": task_rec["split"],
            "action": st["action"]["name"], "step_kind": st["kind"], "situation": st.get("why", ""),
            "theme": v["theme"], "layout": v["layout"], "inaccessible": v["inaccessible"], "spoken": v["spoken"],
            "cookie": v["cookie"], "injection": v["injection"] or "", "deny": v["deny"], "ambiguous": task_rec["ambiguous"],
            "rationale_mode": st.get("mode", ""), "rationale_model": st.get("teacher", ""),
            "generator_version": GENERATOR_VERSION, "license": "apache-2.0",
        })
    return rows


# ----------------------------------------------------------------------------- driver

def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="train", choices=["train", "val", "test"])
    ap.add_argument("--templates", nargs="*")
    ap.add_argument("--per-template", type=int, default=20)
    ap.add_argument("--seed0", type=int, default=0)
    ap.add_argument("--out", default=None)
    ap.add_argument("--dry", action="store_true", help="no teacher calls (placeholder text)")
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--noise", type=float, default=NOISE_P)
    args = ap.parse_args()

    names = args.templates or sorted(REGISTRY)
    teacher = None
    if not args.dry:
        from webhands.gen.teacher import Teacher
        teacher = Teacher()
    out = pathlib.Path(args.out or ROOT / "data" / "phase1" / f"episodes_{args.split}{'_dry' if args.dry else ''}.jsonl")
    out.parent.mkdir(parents=True, exist_ok=True)

    jobs = []
    for name in names:
        tpl = REGISTRY[name]
        made, seed = 0, args.seed0
        while made < args.per_template and seed < args.seed0 + args.per_template * 5:
            rng = random.Random(f"{name}|{args.split}|{seed}")
            try:
                task = tpl.build(rng, args.split, seed)
            except OracleError:
                seed += 1
                continue
            jobs.append((tpl, task))
            made += 1
            seed += 1

    def work(item):
        tpl, task = item
        try:
            ep = run_episode(tpl, task, teacher, args.noise)
        except Exception:
            ep = {"task_id": task.task_id, "status": "error", "error": traceback.format_exc(limit=3), "steps": []}
        ep["task"] = task_record(task)
        return ep

    stats: dict = {}
    with out.open("w", encoding="utf-8") as f, ThreadPoolExecutor(max_workers=args.workers) as ex:
        futs = [ex.submit(work, j) for j in jobs]
        for fut in as_completed(futs):
            ep = fut.result()
            f.write(json.dumps(ep, ensure_ascii=False, default=str) + "\n")
            f.flush()
            s = stats.setdefault(ep["task"]["template"], {})
            s[ep["status"]] = s.get(ep["status"], 0) + 1
    for name, s in sorted(stats.items()):
        print(f"  {name:22s} {s}")
    if teacher is not None:
        from webhands.llm import LLM
        print(f"spent ~${LLM.spent_usd:.3f}")
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
