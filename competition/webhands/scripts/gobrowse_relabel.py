"""Hindsight goal relabelling for Go-Browse.

Go-Browse's task goals were proposed by Claude-3.7-Sonnet and GPT-4o (paper, Section 4: NavExplorer /
PageExplorer). Only the Qwen2.5-7B solver runs are used here, but their goals are still model text we do not train on.
This script writes a NEW goal for every trajectory from what the Qwen run actually did - the start page, each
action with the element it touched, and the final message or give-up reason - without ever showing the original
goal or the solver's thoughts to the teacher (DeepSeek V4.1-Flash-1017). A judge from another family (GLM) then
checks that the trajectory really accomplishes the new goal and that the goal does not leak the answer.

Usage: python scripts/gobrowse_relabel.py  ->  data/public/clean/gobrowse_qwen_relabeled.jsonl
"""

from __future__ import annotations

import argparse
import json
import pathlib
import re
import sys
import threading
from concurrent.futures import ThreadPoolExecutor

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from webhands import webfmt  # noqa: E402
from webhands.gen.teacher_web import (JUDGE_CONC, JUDGE_ENDPOINT, JUDGE_POOL, TEACHER_CONC,  # noqa: E402
                                      TEACHER_ENDPOINT, TEACHER_POOL, Pool)
from webhands.llm import extract_json  # noqa: E402

SRC = ROOT / "data" / "public" / "clean" / "gobrowse_qwen.jsonl"
OUT = ROOT / "data" / "public" / "clean" / "gobrowse_qwen_relabeled.jsonl"
LOG = ROOT / "data" / "phase1" / "logs" / "gobrowse_relabel.jsonl"

WRITE = """A person asked a web assistant to do something on a website. You do not know what they asked. Below is
exactly what the assistant did, step by step, and how it ended. Write the request the person most likely made.

WEBSITE: {site} (start URL: {url})
START PAGE (excerpt):
{page}

WHAT THE ASSISTANT DID:
{steps}

Rules for the request:
- Write it as the person would type it to an assistant: one natural sentence or question, at most 30 words.
- It must be fully accomplished by the steps above (or, if the run ended by giving up, it is the request the
  assistant explained it could not do). Include the specific names and values the steps used (search terms,
  typed text, chosen options), but do not describe the clicks themselves.
- If the run ended with a message reporting information, ask for that information WITHOUT stating the answer.
- No element ids, no mention of "the assistant", no step-by-step instructions.
Return JSON only: {{"goal": "..."}}"""

CHECK = """Check a task description against a recorded web-assistant run.

TASK: {goal}

RUN:
{steps}

Answer strictly:
1. accomplished: does the run fully accomplish TASK (or, if it ends by giving up, is TASK exactly what it says it
   could not do)? Every specific detail in TASK must be supported by the run.
2. no_leak: does TASK avoid stating the answer that the final message reports?
3. natural: is TASK a plausible, natural user request (not a list of clicks)?
Return JSON only: {{"accomplished": true|false, "no_leak": true|false, "natural": true|false, "problem": "short"}}"""


def describe(t: dict) -> tuple[str, str, str]:
    """(start url, start page excerpt, numbered step list) from the solver run, without goal or thoughts."""
    steps = t["steps"]
    first = next((s for s in steps if s.get("obs_text")), {})
    page = "\n".join((first.get("obs_text") or "").split("\n")[:60])
    by_step = {s.get("orig_step"): s for s in steps}
    seq = (t.get("meta") or {}).get("all_actions") or [{"orig_step": s.get("orig_step"), "action": s.get("action")}
                                                       for s in steps]
    lines, last_obs = [], first.get("obs_text") or ""
    for n, item in enumerate(seq, 1):
        s = by_step.get(item.get("orig_step")) or {}
        if s.get("obs_text"):
            last_obs = s["obs_text"]
        a = s.get("action") or item.get("action") or {}
        name, args = a.get("name"), dict(a.get("args") or {})
        if not name or name == "noop":
            continue
        if name == "send_msg_to_user":
            lines.append(f"{n}. FINAL MESSAGE to the person: {args.get('text', '')}")
            continue
        if name == "report_infeasible":
            lines.append(f"{n}. GAVE UP, explaining: {args.get('reason', '')}")
            continue
        el = ""
        if args.get("bid") is not None:
            line = webfmt.element_line(last_obs, str(args["bid"])) or ""
            el = re.sub(r"^\s*\[[^\]]+\]\s*", "", line).strip()[:140]
        extra = {k: v for k, v in args.items() if k != "bid"}
        lines.append(f"{n}. {name}" + (f" on {el}" if el else "") + (f" {json.dumps(extra, ensure_ascii=False)}"
                                                                     if extra else ""))
    return first.get("url") or "unknown", page, "\n".join(lines)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()
    trajs = [json.loads(line) for line in open(SRC, encoding="utf-8")]
    if args.limit:
        trajs = trajs[:args.limit]
    teacher = Pool(TEACHER_POOL, TEACHER_ENDPOINT, TEACHER_CONC, reasoning_effort="low", temperature=0.3,
                   max_tokens=3000)
    judge = Pool(JUDGE_POOL, JUDGE_ENDPOINT, JUDGE_CONC, reasoning_effort="low", temperature=0.1, max_tokens=3000,
                 require_licence_clean=False)
    lock = threading.Lock()
    log = open(LOG, "w", encoding="utf-8")

    def work(t):
        url, page, steps = describe(t)
        if not steps:
            return None, "no_steps"
        prompt = WRITE.format(site=t.get("site", ""), url=url, page=page, steps=steps)
        goal, verdict = None, None
        for seed in range(2):
            try:
                _, rep = teacher.chat([{"role": "user", "content": prompt}], seed=seed, tries=3)
                goal = str(extract_json(rep.content).get("goal", "")).strip()
            except Exception:
                goal = None
            if not goal or re.search(r"\[\d+\]|\bassistant\b", goal, re.I) or len(goal.split()) > 40:
                continue
            try:
                _, rep = judge.chat([{"role": "user", "content": CHECK.format(goal=goal, steps=steps)}], seed=0,
                                    tries=3)
                verdict = extract_json(rep.content)
            except Exception:
                verdict = None
            if verdict and all(verdict.get(k) for k in ("accomplished", "no_leak", "natural")):
                break
        ok = bool(verdict) and all(verdict.get(k) for k in ("accomplished", "no_leak", "natural"))
        with lock:
            log.write(json.dumps({"traj_id": t["traj_id"], "goal": goal, "ok": ok, "verdict": verdict},
                                 ensure_ascii=False) + "\n")
            log.flush()
        if not ok:
            return None, "rejected"
        t2 = dict(t)
        t2["goal"] = goal
        t2["meta"] = {**(t.get("meta") or {}), "goal_source": "hindsight relabel (DeepSeek V4.1-Flash-1017), "
                                                              "judge-checked; original model-written goal discarded"}
        for s in t2["steps"]:
            s.pop("src_thought", None)
        return t2, "ok"

    stats: dict = {}
    seen = set()
    with ThreadPoolExecutor(args.workers) as ex, open(OUT, "w", encoding="utf-8") as f:
        for t2, status in ex.map(work, trajs):
            if t2 is not None and t2["goal"].lower() in seen:
                status, t2 = "duplicate_goal", None
            stats[status] = stats.get(status, 0) + 1
            if t2 is not None:
                seen.add(t2["goal"].lower())
                f.write(json.dumps(t2, ensure_ascii=False) + "\n")
    log.close()
    print(stats)


if __name__ == "__main__":
    main()
