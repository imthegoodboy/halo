"""Teacher + judge for public web trajectories (gold actions from humans or other agents).

Per step:
  free   - the teacher sees exactly what the agent sees and picks the next action. If it matches the gold
           action, its own reasoning is kept.
  guided - otherwise it is told the gold action and writes the reasoning that leads to it.
  judge  - a different model checks guided steps (and a sample of free ones): is the reasoning grounded in
           the page, does it justify the action, is the action a sensible step toward the goal? Steps that fail
           stay in the history but are not trained on.
Only teacher text enters the dataset. Prompts here are instructions, never training text.
"""

from __future__ import annotations

import json
import os
import re
import threading
import time
from dataclasses import dataclass, field

from webhands import webfmt
from webhands.gen.teacher import LEAK, MARKDOWN, _grounded
from webhands.llm import LLM, extract_json
from webhands.textnorm import norm

TEACHER = os.environ.get("WEBHANDS_TEACHER_WEB", "deepseek-ai/DeepSeek-V4.1-Flash-1017-Fast")
TEACHER_ENDPOINT = os.environ.get("WEBHANDS_TEACHER_ENDPOINT", "baseten")
JUDGE = os.environ.get("WEBHANDS_JUDGE_WEB", "zai-org/GLM-5.3-Flash")
JUDGE_ENDPOINT = os.environ.get("WEBHANDS_JUDGE_ENDPOINT", "baseten")
# Baseten rate-limits per model deployment: spread calls over a pool, each deployment with its own cap.
# Baseten only by default (competition credits). OpenRouter can be added via the env vars, but it bills the
# OpenRouter balance: measured ~$19/hour at full speed on 2026-12-05, so it is OFF unless asked for.
TEACHER_POOL = os.environ.get(
    "WEBHANDS_TEACHER_POOL",
    "baseten:deepseek-ai/DeepSeek-V4.1-Flash-1017-Fast@x2,baseten:deepseek-ai/DeepSeek-V4.1-Flash-1017").split(",")
JUDGE_POOL = os.environ.get(
    "WEBHANDS_JUDGE_POOL",
    "baseten:zai-org/GLM-5.3-Flash,baseten:zai-org/GLM-5.2-Fast,baseten:zai-org/GLM-5.3,baseten:zai-org/GLM-5.4,"
    "baseten:zai-org/GLM-5.2").split(",")
FREE_P = float(os.environ.get("WEBHANDS_FREE_P", "0.25"))   # share of steps where the teacher first picks the action
TEACHER_CONC = int(os.environ.get("WEBHANDS_TEACHER_CONC", "10"))    # per deployment, per process
JUDGE_CONC = int(os.environ.get("WEBHANDS_JUDGE_CONC", "4"))         # per deployment, per process


class Pool:
    """Several deployments behind one call: reuse any cached answer, else round-robin with per-deployment caps,
    falling through to the next deployment when one is rate-limited or overloaded."""

    def __init__(self, models: list[str], endpoint: str, conc: int, **kw):
        self.items = []
        for entry in models:
            mult = 1
            if "@x" in entry:                       # "@x3" = this deployment gets 3x the base concurrency
                entry, m_ = entry.rsplit("@x", 1)
                mult = int(m_)
            ep, m = entry.split(":", 1) if ":" in entry and entry.split(":", 1)[0] in ("baseten", "openrouter") \
                else (endpoint, entry)
            self.items.append((m, LLM(m, endpoint=ep, **kw), threading.BoundedSemaphore(conc * mult)))
        self._rr = 0
        self._lock = threading.Lock()

    def chat(self, messages: list[dict], seed: int, tries: int = 4):
        for m, llm, _ in self.items:
            r = llm.cached(messages, seed=seed)
            if r is not None:
                return m, r
        with self._lock:
            start = self._rr
            self._rr += 1
        n = len(self.items)
        # deployments with the most free slots first (ties rotate), so bigger deployments take more of the load
        order = sorted(range(n), key=lambda i: (-self.items[i][2]._value, (i - start) % n))
        last = None
        for k in range(n * 2):
            m, llm, sem = self.items[order[k % n]]
            try:
                with sem:
                    return m, llm.chat(messages, seed=seed, tries=tries)
            except Exception as err:          # rate limit / overload: try the next deployment
                last = err
                time.sleep(2)
        raise RuntimeError(f"all deployments failed: {last}")

VISUAL = re.compile(r"\b(screenshot|screen ?shot|coordinates?|pixels? at|cursor|toast|bounding box|bbox|on the screen)\b", re.I)

STYLE = (
    "Thinking rules: 1 to 3 short plain sentences, first person, present tense. Say what you see on the PAGE (or in "
    "HISTORY) that matters for the next step and why this action moves toward the GOAL. Mention the element id in "
    "square brackets (like [146]) when acting on an element. Do not restate the whole goal. Use only facts visible in "
    "GOAL, HISTORY or PAGE; never invent names, numbers, prices or ids; you cannot see images or layout, only the text "
    "tree. If the previous step did not work as expected, say so briefly. Vary your wording. No markdown, no lists."
)
FREE_TASK = ("\n\n---\nDecide the single next action. Reply with JSON only: "
             '{{"thinking": "...", "tool": "<tool name>", "args": {{...}}}}\n{style}')
GUIDED_TASK = ("\n\n---\nThe next action is already decided: {action}{elem}. Write the thinking that leads to exactly "
               "this action, as your own reasoning from what you see; do not mention that it was given to you.{extra}\n"
               'Reply with JSON only: {{"thinking": "..."{keys}}}\n{style}')
JUDGE_PROMPT = (
    "You review one step of a web agent's training data. The agent sees only the text below (no screenshots).\n\n"
    "=== WHAT THE AGENT SEES ===\n{user}\n=== END ===\n\nACTION TAKEN: {action}\nAGENT'S THINKING: {thinking}\n\n"
    "Answer three questions strictly:\n"
    "1. grounded: does the thinking state only things supported by the GOAL, HISTORY or PAGE text (no invented "
    "names, numbers, page contents or visual details)?\n"
    "2. justified: does the thinking actually explain why THIS action on THIS element is the next step?\n"
    "3. sensible: is the action a reasonable next step toward the goal given the page (not random, not clearly "
    "wrong, not targeting an unrelated element)?\n"
    'Return JSON only: {{"grounded": true|false, "justified": true|false, "sensible": true|false, "problem": "short"}}'
)


@dataclass
class WebFill:
    thinking: str
    args: dict
    mode: str
    attempts: int
    judge: dict | None = None
    notes: list = field(default_factory=list)
    notes_retried: bool = False


def same_action(gold: dict, tool: str, args: dict) -> bool:
    if tool != gold["name"]:
        return False
    for k, v in gold["args"].items():
        got = args.get(k)
        if k in ("text", "reason"):          # free text: any wording
            continue
        if k in ("delta_x", "delta_y"):
            try:
                if (float(got) > 0) != (float(v) > 0):
                    return False
            except (TypeError, ValueError):
                return False
            continue
        a = re.sub(r"\s+", " ", str(got or "")).strip().lower()
        b = re.sub(r"\s+", " ", str(v or "")).strip().lower()
        if a != b:
            return False
    return True


def check_thinking(th: str, gold: dict, user: str) -> list[str]:
    errs = []
    words = len(th.split())
    if not 6 <= words <= 90:
        errs.append(f"length {words}")
    if LEAK.search(th):
        errs.append("leak")
    if MARKDOWN.search(th):
        errs.append("markdown")
    if VISUAL.search(th):
        errs.append(f"visual: {VISUAL.search(th).group(0)}")
    bad = _grounded(th, user)
    if bad:
        errs.append(f"ungrounded {bad[:4]}")
    page_ids = set(re.findall(r"^\s*\[(\w+)\]", user.split("\nPAGE:\n", 1)[-1], re.M))
    stale = [x for x in re.findall(r"\[(\w+)\]", th) if x not in page_ids]
    if stale:
        errs.append(f"ids not on page {stale[:3]}")
    bid = gold["args"].get("bid")
    if bid:
        name = webfmt.element_name(user.split("\nPAGE:\n", 1)[-1], bid)
        if f"[{bid}]" not in th and str(bid) not in re.findall(r"\w+", th) and not (name and name.lower()[:25] in th.lower()):
            errs.append("does not name the element")
    return errs


def check_text(txt: str, user: str) -> list[str]:
    if not txt.strip():
        return ["empty"]
    errs = []
    if len(txt) > 500:
        errs.append("too long")
    if MARKDOWN.search(txt):
        errs.append("markdown")
    bad = _grounded(txt, user)
    if bad:
        errs.append(f"ungrounded {bad[:4]}")
    return errs


class WebTeacher:
    def __init__(self, model: str = TEACHER, endpoint: str = TEACHER_ENDPOINT, judge: str | None = JUDGE,
                 judge_endpoint: str = JUDGE_ENDPOINT, effort: str | None = "low"):
        self.model = "deepseek-ai/DeepSeek-V4.1-Flash-1017"          # provenance: same weights in every deployment
        pool = TEACHER_POOL if model == TEACHER else [model]
        self.teachers = Pool(pool, endpoint, TEACHER_CONC, reasoning_effort=effort, temperature=0.7, max_tokens=4000)
        self.judge_model = ",".join(JUDGE_POOL) if judge else None
        self.judges = (Pool(JUDGE_POOL if judge == JUDGE else [judge], judge_endpoint, JUDGE_CONC,
                            reasoning_effort="low", temperature=0.1, max_tokens=1500, require_licence_clean=False)
                       if judge else None)   # judge verdicts are never training data
        self.judge = self.judges
        self.system = webfmt.system_prompt()
        self.tools_text = "\n".join(
            f"- {t['function']['name']}({', '.join(t['function']['parameters']['properties'])}): "
            f"{t['function']['description']}" for t in webfmt.tool_schemas())

    def _free_cached(self, user: str) -> bool:
        sys = f"{self.system}\n\nTools:\n{self.tools_text}"
        msgs = [{"role": "system", "content": sys}, {"role": "user", "content": user + FREE_TASK.format(style=STYLE)}]
        return any(llm.cached(msgs, seed=100) is not None for _, llm, _ in self.teachers.items)

    def _ask(self, user: str, task: str, seed: int) -> dict:
        sys = f"{self.system}\n\nTools:\n{self.tools_text}"
        _, rep = self.teachers.chat([{"role": "system", "content": sys}, {"role": "user", "content": user + task}],
                                    seed=seed, tries=4)
        return extract_json(rep.content)

    def judge_step(self, user: str, gold: dict, thinking: str) -> dict:
        if self.judge is None:
            return {"grounded": True, "justified": True, "sensible": True, "problem": "no judge"}
        msg = [{"role": "user", "content": JUDGE_PROMPT.format(
            user=user, action=webfmt.action_str(gold["name"], gold["args"]), thinking=thinking)}]
        rep, used, last = None, None, None
        for round_ in range(3):                    # rate limits: wait and try again, never count as a rejection
            try:
                used, rep = self.judges.chat(msg, seed=0, tries=3)
                break
            except Exception as err:
                last = err
                time.sleep(20 * (round_ + 1))
        if rep is None:
            return {"error": True, "problem": f"judge unavailable: {str(last)[:80]}"}
        try:
            v = extract_json(rep.content)
            if isinstance(v, dict):
                v["_model"] = used
                return v
        except Exception:
            pass
        return {"grounded": False, "justified": False, "sensible": False, "problem": "judge output unreadable",
                "_model": used}

    def fill(self, user: str, gold: dict, free_tries: int = 1, guided_tries: int = 3,
             judge_free: bool = False) -> WebFill | None:
        notes, attempts = [], 0
        free_args = [k for k in ("text", "reason") if k in gold["args"]]
        if free_tries == 0 and self._free_cached(user):
            free_tries = 1                         # already paid for in an earlier run: reuse it
        for k in range(free_tries):
            attempts += 1
            try:
                out = self._ask(user, FREE_TASK.format(style=STYLE), seed=100 + k)
                tool, args, th = out.get("tool"), out.get("args") or {}, norm(str(out.get("thinking", "")).strip())
            except Exception as err:
                notes.append(f"free{k}: {str(err)[:60]}")
                continue
            if not same_action(gold, tool, args):
                notes.append(f"free{k}: chose {tool}")
                continue
            errs = check_thinking(th, gold, user)
            filled = {}
            for a in free_args:          # free text written by the teacher replaces the source's text
                filled[a] = norm(str(args.get(a, "")).strip())
                errs += check_text(filled[a], user)
            if not errs:
                fill = WebFill(th, filled, "free", attempts, notes=notes)
                if judge_free:
                    fill.judge = self.judge_step(user, {**gold, "args": {**gold["args"], **filled}}, th)
                return fill
            notes.append(f"free{k}: {errs}")
        bid = gold["args"].get("bid")
        elem = ""
        if bid:
            line = webfmt.element_line(user.split("\nPAGE:\n", 1)[-1], bid)
            elem = f" (element: {line})" if line else ""
        extra = ""
        keys = ""
        if free_args:
            a = free_args[0]
            extra = (f' Also write the "{a}" argument: a short plain message to the user that keeps the meaning of '
                     f'"{gold["args"][a]}", using only facts visible above.')
            keys = f', "{a}": "..."'
        shown = {k: v for k, v in gold["args"].items() if k not in free_args}
        for k in range(guided_tries):
            attempts += 1
            try:
                out = self._ask(user, GUIDED_TASK.format(action=webfmt.action_str(gold["name"], shown), elem=elem,
                                                         extra=extra, keys=keys, style=STYLE), seed=200 + k)
                th = norm(str(out.get("thinking", "")).strip())
            except Exception as err:
                notes.append(f"guided{k}: {str(err)[:60]}")
                continue
            errs = check_thinking(th, gold, user)
            filled = {}
            for a in free_args:
                filled[a] = norm(str(out.get(a, "")).strip())
                errs += check_text(filled[a], user)
            if errs:
                notes.append(f"guided{k}: {errs}")
                continue
            fill = WebFill(th, filled, "guided", attempts, notes=notes)
            fill.judge = self.judge_step(user, {**gold, "args": {**gold["args"], **filled}}, th)
            j = fill.judge or {}
            if not judge_ok(j) and j.get("sensible") and not fill.notes_retried:
                # the action is fine but the reasoning overstated something: one retry with the reviewer's note
                fill.notes_retried = True
                feedback = (f" A reviewer found a problem with an earlier draft: {str(j.get('problem', ''))[:300]} "
                            "Avoid it: state only what the page text shows.")
                try:
                    out = self._ask(user, GUIDED_TASK.format(action=webfmt.action_str(gold["name"], shown), elem=elem,
                                                             extra=extra + feedback, keys=keys, style=STYLE), seed=300)
                    th2 = norm(str(out.get("thinking", "")).strip())
                    filled2 = {a: norm(str(out.get(a, "")).strip()) for a in free_args}
                    errs2 = check_thinking(th2, gold, user) + [e for a in free_args for e in check_text(filled2[a], user)]
                    if not errs2:
                        j2 = self.judge_step(user, {**gold, "args": {**gold["args"], **filled2}}, th2)
                        if judge_ok(j2):
                            return WebFill(th2, filled2, "guided_retry", attempts + 1, judge=j2, notes=notes)
                except Exception as err:
                    notes.append(f"retry: {str(err)[:60]}")
            return fill
        return None


def judge_ok(j: dict | None) -> bool:
    return j is None or (not j.get("error") and bool(j.get("grounded")) and bool(j.get("justified"))
                         and bool(j.get("sensible")))


def judge_error(j: dict | None) -> bool:
    return bool(j and j.get("error"))
