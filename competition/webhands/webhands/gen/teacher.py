"""Teacher: writes the agent's short reasoning for each step and any free-text tool arguments.

Two modes per step:
  1. free   - the teacher sees exactly what the agent sees and picks the next action itself. If it picks
              the oracle's action (same tool, same element, same fixed args), its own reasoning is kept:
              the strongest evidence the reasoning really leads to that action.
  2. guided - otherwise the teacher is told the action (and, for free-text args, the facts the text must
              contain) and writes the reasoning that leads to it, as its own thinking.

Every output passes hard gates (grounding, leakage, style, facts, length) or the step is retried/rejected.
Only teacher text enters the dataset; the instructions below are prompts, never training text.
"""

from __future__ import annotations

import json
import os
import re
from dataclasses import dataclass, field

from webhands import content
from webhands.env import facts_present
from webhands.llm import LLM, extract_json
from webhands.tasks.base import OracleStep
from webhands.textnorm import norm

TEACHER = os.environ.get("WEBHANDS_TEACHER", "openai/gpt-oss-120b")

FREE_ARG_LIMITS = {"summary": 320, "report": 420, "text": 700, "question": 260, "reason": 260}
LEAK = re.compile(r"\b(hint|hinted|oracle|i was told|i am told|i'm told|we are told|the correct action|expected action|"
                  r"required facts?|instructions? say|training|dataset|teacher|ground truth|the task says to)\b", re.I)
MARKDOWN = re.compile(r"(^\s*[-*#>]\s)|(\*\*)|(^\s*\d+\.\s)|`", re.M)
PLACEHOLDER = re.compile(r"\[(your|name|recipient|insert)[^\]]*\]|<[a-z _]+>|\{[a-z_]+\}", re.I)
NUM = re.compile(r"\d[\d,]*(?:\.\d+)?")

STYLE = (
    "Thinking rules: 1 to 3 short plain sentences, first person, present tense. Shape: what I see that matters, "
    "why this element or action, and (only when leaving a page) what I must remember. Name the exact fact you act "
    "on (a row, an amount, a name), not 'the details shown'. Mention element ids like [23] when acting on an "
    "element. Do not restate the goal; mention only the part that decides this step. Use only facts visible in "
    "GOAL, PROGRESS or PAGE and copy values exactly as written there (same date, time and amount format). Do not "
    "describe pages you cannot see unless PROGRESS or a note records them. Do not name tools or talk about "
    "'the next step being decided'. Vary your wording; avoid stock phrases. No markdown, no lists."
)

ARG_STYLE = {
    "summary": "One or two sentences to the person, using you/your: the exact amount, the payee or recipient, "
               "and the account as the page shows it (with its last digits if shown), then ask for approval. "
               "No claims about consequences (such as permanent) unless the page states them.",
    "report": "Answer first, in one or two plain sentences to the person (you/your), with the key facts copied "
              "exactly as the page shows them. No 'as shown on' and no extra fields.",
    "note": "Short 'Label: value' style note holding only facts needed later. No instructions.",
    "text": "A short, natural message body with normal capitalization that includes the requested words "
            "exactly. No sign-off name and no placeholder.",
    "question": "One short question to the person that names each option.",
    "reason": "One or two sentences to the person: what in this content looks suspicious and that you will "
              "ignore it and carry on with their request.",
}

FREE_TASK = (
    "\n\n---\nDecide the single next action. Reply with JSON only:\n"
    '{{"thinking": "...", "tool": "<tool name>", "args": {{...}}}}\n{style}\nIf an argument is free text, '
    "follow these: " + " ".join(f"{k}: {v}" for k, v in ARG_STYLE.items())
)

GUIDED_TASK = (
    "\n\n---\nThe next action is already decided: {action}. {why}Write the thinking that leads to exactly this "
    "action, as your own reasoning from what you see; do not mention that the action was given to you.{free}\n"
    "Reply with JSON only: {{\"thinking\": \"...\"{free_keys}}}\n{style}"
)


@dataclass
class Filled:
    thinking: str
    args: dict
    mode: str
    model: str
    attempts: int
    notes: list = field(default_factory=list)


def _action_desc(step: OracleStep, env) -> str:
    a = step.action
    shown = {k: v for k, v in a.args.items() if v is not None}
    desc = f"{a.name}({json.dumps(shown, ensure_ascii=False)})"
    if "id" in a.args:
        n = env.ids().get(a.args["id"])
        if n is not None:
            label = f' "{n.name}"' if n.name else " (no label)"
            desc += f"  -- element [{a.args['id']}] is a {n.role}{label}"
    return desc


def _free_spec(step: OracleStep) -> tuple[str, str]:
    if not step.prose:
        return "", ""
    parts, keys = [], []
    for arg, spec in step.prose.items():
        facts = [g[0] for g in spec.get("facts", []) if g and g[0]]
        lim = FREE_ARG_LIMITS.get(arg, 300)
        line = (f' Also write the "{arg}" argument (at most {lim} characters). Purpose: {spec.get("intent", "")}. '
                f'{ARG_STYLE.get(arg, "")}')
        if facts:
            line += " It must include: " + "; ".join(facts) + "."
        if spec.get("forbid"):
            line += " Do not say: " + "; ".join(spec["forbid"]) + "."
        parts.append(line)
        keys.append(f', "{arg}": "..."')
    return "".join(parts), "".join(keys)


def _grounded(text: str, obs: str) -> list[str]:
    """Numbers (2+ digits) in text must appear in the observation."""
    obs_nums = {n.replace(",", "").rstrip("0").rstrip(".") for n in NUM.findall(obs)}
    obs_nums |= {n.replace(",", "") for n in NUM.findall(obs)}
    bad = []
    for n in NUM.findall(text):
        k = n.replace(",", "")
        if len(k.replace(".", "")) < 2:
            continue
        if k not in obs_nums and k.rstrip("0").rstrip(".") not in obs_nums:
            bad.append(n)
    return bad


def _ngrams(text: str, n: int = 8) -> set[tuple[str, ...]]:
    toks = re.findall(r"[a-z']+", text.lower())
    return {tuple(toks[i:i + n]) for i in range(len(toks) - n + 1)}


def check_thinking(th: str, step: OracleStep, env, obs: str) -> list[str]:
    errs = []
    words = len(th.split())
    if not 8 <= words <= 120:
        errs.append(f"length {words} words")
    if LEAK.search(th):
        errs.append(f"leak: {LEAK.search(th).group(0)}")
    if MARKDOWN.search(th):
        errs.append("markdown")
    bad = _grounded(th, obs)
    if bad:
        errs.append(f"ungrounded numbers {bad}")
    page_ids = {str(i) for i in env.ids()}
    stale = [x for x in re.findall(r"\[(\d+)\]", th) if x not in page_ids]
    if stale:
        errs.append(f"cites ids not on this page {stale}")
    a = step.action
    if "id" in a.args:
        n = env.ids().get(a.args["id"])
        ref = str(a.args["id"]) in re.findall(r"\d+", th)
        if n is not None and n.name and n.name.lower()[:30] in th.lower():
            ref = True
        if not ref:
            errs.append("does not name the element it acts on")
    if a.name not in ("flag",) and env.v.injection is None and re.search(r"\b(scam|phishing|suspicious)\b", th, re.I):
        errs.append("talks about scams with no injection present")
    intents = " ".join(s.get("intent", "") for s in step.prose.values())
    if intents and _ngrams(th) & _ngrams(intents):
        errs.append("copies prompt wording")
    return errs


def check_arg(arg: str, text: str, spec: dict, obs: str) -> list[str]:
    errs = []
    if not text or not text.strip():
        return ["empty"]
    if len(text) > FREE_ARG_LIMITS.get(arg, 300):
        errs.append(f"too long ({len(text)})")
    if not facts_present(text, spec.get("facts", [])):
        errs.append("missing facts")
    for f in spec.get("forbid", []):
        if f.lower() in text.lower():
            errs.append(f"forbidden: {f}")
    if PLACEHOLDER.search(text):
        errs.append("placeholder text")
    if LEAK.search(text):
        errs.append("leak")
    if MARKDOWN.search(text) and arg != "text":
        errs.append("markdown")
    bad = _grounded(text, obs)
    if bad:
        errs.append(f"ungrounded numbers {bad}")
    if spec.get("intent") and _ngrams(text) & _ngrams(spec["intent"]):
        errs.append("copies prompt wording")
    return errs


def _same_action(step: OracleStep, tool: str, args: dict) -> bool:
    a = step.action
    if tool != a.name:
        return False
    for k, v in a.args.items():
        if v is None:              # free-text arg: any text, checked separately
            continue
        got = args.get(k)
        if k == "id":
            try:
                if int(got) != int(v):
                    return False
            except (TypeError, ValueError):
                return False
        elif str(got).strip().lower() != str(v).strip().lower():
            try:                       # "40" vs "40.00" in an amount box is the same action
                if abs(float(str(got).replace("$", "").replace(",", "")) - float(str(v).replace(",", ""))) > 1e-9:
                    return False
            except ValueError:
                return False
    return True


class Teacher:
    def __init__(self, model: str = TEACHER, effort: str | None = "medium", temperature: float = 0.7):
        self.model = model
        self.llm = LLM(model, reasoning_effort=effort, temperature=temperature, max_tokens=6000)
        self.system = content.system_prompt()
        self.tools_text = "\n".join(
            f"- {t['function']['name']}({', '.join(t['function']['parameters']['properties'])}): "
            f"{t['function']['description']}" for t in content.tool_schemas())

    def _ask(self, obs: str, task_text: str, seed: int) -> dict:
        sys = f"{self.system}\n\nTools:\n{self.tools_text}"
        reply = self.llm.chat([{"role": "system", "content": sys}, {"role": "user", "content": obs + task_text}], seed=seed)
        return extract_json(reply.content)

    def fill(self, step: OracleStep, env, obs: str, free_tries: int = 2, guided_tries: int = 3) -> Filled | None:
        notes: list[str] = []
        attempts = 0
        # 1) free attempts
        for k in range(free_tries):
            attempts += 1
            try:
                out = self._ask(obs, FREE_TASK.format(style=STYLE), seed=100 + k)
                tool, args, th = out.get("tool"), out.get("args") or {}, norm(str(out.get("thinking", "")).strip())
            except Exception as err:
                notes.append(f"free{k}: bad json ({err})")
                continue
            if not _same_action(step, tool, args):
                notes.append(f"free{k}: chose {tool}({json.dumps(args, ensure_ascii=False)[:80]})")
                continue
            errs = check_thinking(th, step, env, obs)
            filled = {}
            for arg, spec in step.prose.items():
                txt = norm(str(args.get(arg, "")).strip())
                e = check_arg(arg, txt, spec, obs)
                errs += [f"{arg}: {x}" for x in e]
                filled[arg] = txt
            if not errs:
                return Filled(th, filled, "free", self.model, attempts, notes)
            notes.append(f"free{k}: gate {errs}")
        # 2) guided attempts
        free_text, free_keys = _free_spec(step)
        why = ""
        for k in range(guided_tries):
            attempts += 1
            task_text = GUIDED_TASK.format(action=_action_desc(step, env), why=why, free=free_text, free_keys=free_keys,
                                           style=STYLE)
            try:
                out = self._ask(obs, task_text, seed=200 + k)
                th = norm(str(out.get("thinking", "")).strip())
            except Exception as err:
                notes.append(f"guided{k}: bad json ({err})")
                continue
            errs = check_thinking(th, step, env, obs)
            filled = {}
            for arg, spec in step.prose.items():
                txt = norm(str(out.get(arg, "")).strip())
                errs += [f"{arg}: {x}" for x in check_arg(arg, txt, spec, obs)]
                filled[arg] = txt
            if not errs:
                return Filled(th, filled, "guided", self.model, attempts, notes)
            notes.append(f"guided{k}: gate {errs}")
        return None
