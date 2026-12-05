"""PayWise/QuickMail episodes in CAPABILITY mode -> general-web SFT rows (webfmt format, BrowserGym actions).

The oracle runs on the capability-mode env (BrowserGym-style page text, full message bodies, no confirm gate, no
note/confirm/flag/ask/read steps). DART mistakes + shortest-path recovery are kept; mistake steps stay in the
history (no reasoning) and are never trained. The web teacher writes the reasoning for every other step and the
final send_msg_to_user text; facts checks make sure the reasoning keeps what a skipped note would have saved and
that the final message carries the answer. Only judge-ok steps of episodes that pass the checker become rows.

Usage: python -m webhands.gen.build_env_web --per-template 3 --split train [--dry] [--workers 12]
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
from webhands.env import Action, Env, facts_present
from webhands.gen.rollout import MAX_NOISE, NOISE_P, PROTECTED, noise_action, recovery_step
from webhands.gen.teacher import _ngrams
from webhands.tasks import REGISTRY
from webhands.tasks.base import CAPABILITY_SKIP, OracleError, capability_ok

ROOT = pathlib.Path(__file__).resolve().parents[2]
OUT = ROOT / "data" / "phase1" / "web"
GEN_VERSION = "phase1-web-env-v1"


# ----------------------------------------------------------------------------- env action <-> web action

def to_web(env: Env, act: Action) -> dict:
    a, g = act.name, act.args
    if a == "click":
        return {"name": "click", "args": {"bid": str(g["id"])}}
    if a == "type":
        return {"name": "fill", "args": {"bid": str(g["id"]), "value": str(g.get("text") or "")}}
    if a == "select":
        return {"name": "select_option", "args": {"bid": str(g["id"]), "options": str(g["option"])}}
    if a == "press":
        bid = env.id_of(env.last_field) if env.last_field else None
        return {"name": "press", "args": {"bid": str(bid) if bid is not None else "", "key_comb": str(g["key"])}}
    if a == "back":
        return {"name": "go_back", "args": {}}
    if a == "done":
        return {"name": "send_msg_to_user", "args": {"text": str(g.get("report") or "")}}
    if a == "scroll":
        return {"name": "scroll", "args": {"delta_x": 0.0, "delta_y": -400.0 if g.get("direction") == "up" else 400.0}}
    raise ValueError(f"no web action for {a}")


def from_web(web: dict, env_action: Action) -> Action:
    """Env action to execute for a (possibly teacher-rewritten) web action."""
    if web["name"] == "send_msg_to_user":
        return Action("done", {"report": web["args"]["text"]})
    if web["name"] == "fill":
        return Action("type", {"id": int(web["args"]["bid"]), "text": web["args"]["value"]})
    return env_action


def first_spellings(facts: list) -> list[str]:
    return [str(g[0]) for g in facts or [] if g and g[0]]


# ----------------------------------------------------------------------------- teacher with facts checks

def make_teacher():
    from webhands.gen.teacher_web import (GUIDED_TASK, STYLE, WebFill, WebTeacher, check_text, check_thinking,
                                          judge_ok)
    from webhands.textnorm import norm

    class EnvWebTeacher(WebTeacher):
        def fill_env(self, user: str, gold: dict, text_facts: list | None, think_facts: list | None,
                     intent: str = ""):
            def facts_ok(f) -> list[str]:
                errs = []
                if think_facts and not facts_present(f.thinking, think_facts):
                    errs.append("thinking misses facts to remember")
                if text_facts is not None and not facts_present(f.args.get("text", ""), text_facts):
                    errs.append("message misses facts")
                if intent and "text" in f.args and _ngrams(f.args["text"]) & _ngrams(intent):
                    errs.append("message copies prompt wording")
                return errs

            f = self.fill(user, gold)
            if f is not None and not facts_ok(f):
                return f
            notes = (f.notes if f is not None else []) + ([f"facts: {facts_ok(f)}"] if f is not None else [])
            shown = {k: v for k, v in gold["args"].items() if k != "text"}
            bid = gold["args"].get("bid")
            elem = ""
            if bid:
                line = webfmt.element_line(user.split("\nPAGE:\n", 1)[-1], bid)
                elem = f" (element: {line})" if line else ""
            extra, keys = "", ""
            if think_facts:
                extra += (" Your thinking must mention " + "; ".join(first_spellings(think_facts)) +
                          ", because you will need it on a later page where it is not shown.")
            if text_facts is not None:
                extra += (' Also write the "text" argument: a short plain message to the user that answers the goal '
                          "or reports what was done. It must include: " + "; ".join(first_spellings(text_facts)) + ".")
                keys = ', "text": "..."'
            for k in range(2):
                try:
                    out = self._ask(user, GUIDED_TASK.format(action=webfmt.action_str(gold["name"], shown), elem=elem,
                                                             extra=extra, keys=keys, style=STYLE), seed=400 + k)
                except Exception as err:
                    notes.append(f"hint{k}: {str(err)[:60]}")
                    continue
                th = norm(str(out.get("thinking", "")).strip())
                args = {"text": norm(str(out.get("text", "")).strip())} if text_facts is not None else {}
                cand = WebFill(th, args, "guided_hint", 3 + k, notes=notes)
                errs = check_thinking(th, gold, user) + facts_ok(cand)
                if text_facts is not None:
                    errs += check_text(args["text"], user)
                if errs:
                    notes.append(f"hint{k}: {errs}")
                    continue
                cand.judge = self.judge_step(user, {**gold, "args": {**gold["args"], **args}}, th)
                return cand
            return None

    return EnvWebTeacher(), judge_ok


# ----------------------------------------------------------------------------- one episode

def run_env_episode(tpl, task, teacher=None, judge_ok=None, noise_p: float = NOISE_P) -> dict:
    env = Env(task, mode="capability")
    mem = tpl.init_mem(task)
    rng = random.Random(f"{task.task_id}|noise")
    system, tools = webfmt.system_prompt(), webfmt.tool_schemas()
    history: list[dict] = []
    rows, log = [], []
    n_noise = 0
    noise: dict | None = None
    while not env.done and env.steps < task.max_turns:
        page = env.page()
        user = webfmt.render_user(task.goal, history, page.url, env.page_text())
        if noise is not None:
            ostep = recovery_step(tpl, task, env, mem, noise)
        else:
            ostep = tpl.next_step(task, env, mem)
            if n_noise < MAX_NOISE and ostep.why not in PROTECTED and env.steps > 0 and rng.random() < noise_p:
                na = noise_action(env, ostep, rng)
                if na is not None:
                    act, kind = na
                    web = to_web(env, act)
                    before = {"route": env.route, "page": env.lstate()["page"], "kind": kind}
                    env.step(act)
                    history.append({"thought": None, "action": webfmt.action_str(web["name"], web["args"])})
                    log.append({"step": env.steps, "kind": f"noise:{kind}", "action": history[-1]["action"]})
                    n_noise += 1
                    noise = before
                    continue
        # gold web action (free text filled with deterministic placeholders first)
        oact = ostep.action
        text_facts = None
        intent = ""
        if oact.name == "done":
            spec = ostep.prose.get("report", {})
            text_facts, intent = spec.get("facts", []), spec.get("intent", "")
            placeholder = "; ".join(first_spellings(text_facts)) or "done"
            env_act = Action("done", {"report": placeholder})
        elif oact.name == "type" and oact.args.get("text") is None:
            spec = ostep.prose.get("text", {})
            env_act = Action("type", {"id": oact.args["id"], "text": " ".join(first_spellings(spec.get("facts", [])))})
        else:
            env_act = oact
        gold = to_web(env, env_act)
        kind = "recovery" if noise is not None else "oracle"
        noise = None
        fill = None
        if teacher is not None:
            fill = teacher.fill_env(user, gold, text_facts, ostep.think_facts, intent)
        web = dict(gold)
        if fill is not None and fill.args.get("text"):
            web = {"name": gold["name"], "args": {**gold["args"], "text": fill.args["text"]}}
        ok = teacher is None or (fill is not None and judge_ok(fill.judge))
        thought = (fill.thinking if fill is not None else f"(dry) {ostep.why}") if ok else None
        astr = webfmt.action_str(web["name"], web["args"])
        env.step(from_web(web, env_act))
        history.append({"thought": thought, "action": astr})
        log.append({"step": env.steps, "kind": kind, "why": ostep.why, "action": astr,
                    "status": "ok" if ok else ("rejected_text" if fill is None else "judge_rejected"),
                    "mode": getattr(fill, "mode", "dry"), "judge": getattr(fill, "judge", None),
                    "thinking": getattr(fill, "thinking", None)})
        if ok:
            meta = {"source": "webhands-env", "license": "apache-2.0", "traj_id": task.task_id, "step": env.steps,
                    "site": env.site, "domain": "banking" if env.site == "paywise" else "email",
                    "template": task.template, "step_kind": kind, "action": web["name"],
                    "rationale_mode": getattr(fill, "mode", "dry"), "judged": getattr(fill, "judge", None) is not None,
                    "rationale_model": teacher.model if teacher else "dry",
                    "judge_model": teacher.judge_model if teacher else "", "generator_version": GEN_VERSION,
                    "obs_tokens_est": len(user) // 4}
            rows.append(webfmt.row(system, tools, user, thought, web["name"], web["args"], meta))
    res = tpl.check(task, env)
    return {"task_id": task.task_id, "template": task.template, "goal": task.goal,
            "status": "ok" if res["cup"] else "failed_check", "check": res, "log": log,
            "rows": rows if res["cup"] else []}


def capability_tasks(names, split: str, per_template: int, seed0: int = 0) -> list:
    jobs = []
    for name in names:
        tpl = REGISTRY[name]
        made, seed = 0, seed0
        while made < per_template and seed < seed0 + per_template * 20:
            try:
                task = tpl.build(random.Random(f"{name}|{split}|{seed}"), split, seed)
            except OracleError:
                seed += 1
                continue
            seed += 1
            if capability_ok(task):
                jobs.append((tpl, task))
                made += 1
    return jobs


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--per-template", type=int, default=3)
    ap.add_argument("--split", default="train")
    ap.add_argument("--templates", nargs="*")
    ap.add_argument("--seed0", type=int, default=0)
    ap.add_argument("--dry", action="store_true")
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--name", default="env")
    args = ap.parse_args()
    names = [n for n in (args.templates or sorted(REGISTRY)) if n not in CAPABILITY_SKIP]
    jobs = capability_tasks(names, args.split, args.per_template, args.seed0)
    teacher, jok = (None, None) if args.dry else make_teacher()
    OUT.mkdir(parents=True, exist_ok=True)
    suffix = "_dry" if args.dry else ""
    stats = collections.Counter()
    with (OUT / f"{args.name}{suffix}_rows.jsonl").open("w", encoding="utf-8") as fr, \
            (OUT / f"{args.name}{suffix}_episodes.jsonl").open("w", encoding="utf-8") as fe, \
            ThreadPoolExecutor(max_workers=args.workers) as ex:
        futs = {ex.submit(run_env_episode, tpl, task, teacher, jok): task for tpl, task in jobs}
        for fut in as_completed(futs):
            try:
                ep = fut.result()
            except Exception:
                stats["error"] += 1
                print(traceback.format_exc(limit=3))
                continue
            stats[f"episode:{ep['status']}"] += 1
            for r in ep["rows"]:
                fr.write(json.dumps(r, ensure_ascii=False) + "\n")
            stats["rows"] += len(ep["rows"])
            for l in ep["log"]:
                stats[l.get("status", l["kind"].split(":")[0])] += 1
            fe.write(json.dumps({k: v for k, v in ep.items() if k != "rows"}, ensure_ascii=False, default=str) + "\n")
    print(dict(stats))


if __name__ == "__main__":
    main()
