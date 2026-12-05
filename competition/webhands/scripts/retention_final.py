"""Build the final general-skill (retention) pool after the independent review.

1. Regenerate When2Call rows with correct tool schemas (the first build lost every `required` list, which taught
   the model to ask for optional arguments). gpt-oss-20b answers itself (self-distillation), same as retention.py.
2. Deterministic filters on every row:
   - structured outputs must parse (JSON / YAML / XML) and validate against the schema in the prompt;
   - no bare refusals, no invented "policy" talk in the thinking;
   - tool calls: no argument values the user never gave (invented years / dates, numbers not in the prompt);
   - no looping thinking, no "I'm ChatGPT" identity claims, no special-token text or pasted transcripts;
   - one row per prompt (normalised user text).
3. A stricter judge (GLM, Baseten) on every non-math row: also rejects made-up statistics, studies, quotes or sources
   presented as real, and guessed tool arguments. Math rows were already checked against the GSM8K gold answer.
4. Licence fix: Nemotron IF chat_if is ODC-BY (the chat subset), not CC BY 4.0.

Usage: python scripts/retention_final.py [--tools-n 650] [--cap-usd 0.3]
  -> data/phase1/retention_final.jsonl (every row passed all checks), stats printed
"""

from __future__ import annotations

import argparse
import collections
import hashlib
import json
import pathlib
import random
import re
import sys
import threading
import xml.dom.minidom
from concurrent.futures import ThreadPoolExecutor

import yaml
from jsonschema import Draft202012Validator

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

import judge_extra as J  # noqa: E402
from webhands.gen import retention as R  # noqa: E402
from webhands.llm import LLM, extract_json  # noqa: E402

DATA = ROOT / "data" / "phase1"
OUT = DATA / "retention_final.jsonl"
TOOLS_V2 = DATA / "retention_tools_v2.jsonl"
VERDICTS = DATA / "judge_extra" / "retention_strict.jsonl"

STRICT = """You grade one chat answer that will be used as training data. Be strict.

=== PROMPT ===
{prompt}
{tools}=== ANSWER ===
{answer}
=== END ===

1. correct: no factual errors, wrong calculations or invented APIs. Made-up statistics, studies, survey numbers,
   quotes, sources, people or customer results presented as real are errors (unless the prompt asks for fiction,
   a template or clearly hypothetical examples).
2. follows: follows EVERY explicit instruction (format, length, words to include or avoid, sections, language).
   For a tool call: right tool, and every argument value is given by the user or clearly implied (no guessed years,
   dates, ids, limits or file names). For declining to call a tool: is that right, and is the reply helpful?
3. complete: fully answers, not cut off.
Return JSON only: {{"correct": true|false, "follows": true|false, "complete": true|false, "problem": "short"}}"""

SPECIAL = re.compile(r"<\|[a-z_]+\|>")
TRANSCRIPT = re.compile(r"^(USER|ASSISTANT|SYSTEM): ", re.M)
REFUSAL = re.compile(r"^\s*(I'm sorry|I am sorry|Sorry|I can(?:not|'t)|I'm unable|I am unable|Unfortunately|"
                     r"I'm not able|I am not able)", re.I)
POLICY = re.compile(r"\b(?:according to|per|under|violat\w*|against|allowed by|disallowed by|comply with)\s+"
                    r"(?:the\s+|our\s+|openai\s+|this\s+)?polic(?:y|ies)\b|\bpolicy (?:says|states|requires|"
                    r"prohibits|forbids|disallows)\b|\b(?:is|are|it's) disallowed\b", re.I)   # invented rules only
IDENTITY = re.compile(r"\bI(?:'m| am) (?:ChatGPT|an AI (?:language )?model (?:developed|created|trained) by OpenAI)|"
                      r"\bcreated by OpenAI\b", re.I)
YEAR = re.compile(r"\b(19|20)\d{2}\b")
INVENTED = re.compile(r"\b(?:system|developer)\s+(?:message|instruction|prompt)s?\b|\b(?:the\s+)?instructions?\s+"
                      r"(?:say|says|state|states|tell)\b|\bas ChatGPT\b|safe[- ]completion|\bmention (?:the )?polic",
                      re.I)
OFFER = re.compile(r"\?|\bI can\b|could you|please (?:provide|share|tell|let me know)|would you like|\bif you\b", re.I)


class _YL(yaml.SafeLoader):
    pass


_YL.yaml_implicit_resolvers = {k: [(t, r) for t, r in v if t != "tag:yaml.org,2002:timestamp"]
                               for k, v in yaml.SafeLoader.yaml_implicit_resolvers.items()}


def key_of(r: dict) -> str:
    return hashlib.sha256(r["messages"].encode()).hexdigest()


def structured_ok(m: list[dict]) -> bool:
    prompt = "\n".join(x["content"] for x in m[:-1])
    ans = m[-1].get("content") or ""
    fmt = "xml" if re.search(r"\bXML\b", prompt) else "yaml" if re.search(r"\bYAML\b", prompt) else "json"
    body = re.sub(r"^```[a-zA-Z]*\n|\n?```\s*$", "", ans.strip())
    if fmt == "xml":
        try:
            xml.dom.minidom.parseString(body.encode())
            return True
        except Exception:
            return False
    try:
        out = json.loads(body) if fmt == "json" else yaml.load(body, Loader=_YL)
    except Exception:
        return False
    user = next((x["content"] for x in m if x["role"] == "user"), "")
    sm = re.search(r"Schema:\s*\n(.*?)(?:\n\s*\n(?:Document|Provide|Generate|Return|Please|Create|Produce|Output)|\Z)",
                   user, re.S)
    if not sm:
        return True
    try:
        sch = json.loads(sm.group(1))
    except Exception:
        try:
            sch = yaml.load(sm.group(1), Loader=_YL)
        except Exception:
            return True
    if isinstance(sch, dict) and "schema" in sch:
        sch = sch["schema"]
    if not isinstance(sch, dict):
        return True
    try:
        return not any(True for _ in Draft202012Validator(sch).iter_errors(out))
    except Exception:
        return True


def _num_in(x: float, prompt: str) -> bool:
    p = prompt.replace(",", "")
    cands = {str(x)} | ({str(int(x))} if float(x).is_integer() else set())
    return any(re.search(rf"(?<![\d.]){re.escape(c)}(?!\d)", p) for c in cands)


def args_grounded(m: list[dict]) -> bool:
    """False if a tool argument holds a value the user never gave (a number not in the prompt, an invented year)."""
    prompt = " ".join(x["content"] for x in m[:-1] if x["role"] in ("user", "system")).lower()
    for tc in m[-1].get("tool_calls") or []:
        args = json.loads(tc["function"]["arguments"])
        for k, v in args.items():
            if re.search(r"current|today|now", k, re.I):
                return False
            for x in (v if isinstance(v, list) else [v]):
                if isinstance(x, bool) or x is None:
                    continue
                if isinstance(x, (int, float)):
                    if x not in (0, 1) and not _num_in(x, prompt):
                        return False
                elif isinstance(x, str):
                    if any(mm.group(0) not in prompt for mm in YEAR.finditer(x)):
                        return False
    return True


def looping(text: str) -> bool:
    sents = [s.strip().lower() for s in re.split(r"[.\n]", text) if len(s.strip()) > 15]
    return bool(sents) and collections.Counter(sents).most_common(1)[0][1] >= 5


def det_filter(r: dict) -> str | None:
    m = json.loads(r["messages"])
    a = m[-1]
    text = (a.get("content") or "") + "\n" + (a.get("thinking") or "")
    if SPECIAL.search(r["messages"]) or any(TRANSCRIPT.search(x.get("content") or "") for x in m if x["role"] == "user"):
        return "special_or_transcript"
    if IDENTITY.search(a.get("content") or ""):
        return "identity_claim"
    if looping(a.get("thinking") or ("" if not a.get("tool_calls") else a.get("content") or "")):
        return "looping"
    if POLICY.search(a.get("thinking") or ("" if not a.get("tool_calls") else a.get("content") or "")):
        return "policy_talk"
    reasoning = a.get("thinking") or ("" if not a.get("tool_calls") else a.get("content") or "")
    has_system = any(x["role"] == "system" for x in m)
    if INVENTED.search(reasoning) and not (has_system and re.search(r"\bsystem\b", reasoning, re.I)):
        return "invented_instruction"
    if not a.get("tool_calls"):
        ans = a.get("content") or ""
        if REFUSAL.match(ans) and len(ans.split()) < 40:
            return "bare_refusal"
        if r["subset"] == "retention/tools" and REFUSAL.match(ans) and not OFFER.search(ans):
            return "apology_without_help"
        if "&nbsp;" in ans or re.search(r"""["']valid["']\s*:\s*false""", ans):
            return "junk_answer"
    elif len(reasoning.strip()) < 30:
        return "empty_reasoning"
    if r["subset"] == "retention/structured" and not structured_ok(m):
        return "structured_invalid"
    if a.get("tool_calls") and not args_grounded(m):
        return "guessed_args"
    return None


def regen_tools(n: int, cap: float) -> list[dict]:
    """When2Call prompts with the corrected schemas; gpt-oss-20b answers (no-call is the reference behaviour)."""
    rng = random.Random("webhands-retention-tools-v2")
    its = R.items("tools", n, rng)
    out = []

    def one(job):
        i, it = job
        if LLM.spent_usd >= cap:
            return None
        return R.distill("tools", it, 7_000_000 + i)
    with ThreadPoolExecutor(12) as ex:
        for row in ex.map(one, list(enumerate(its))):
            if row:
                out.append(row)
    with open(TOOLS_V2, "w", encoding="utf-8") as f:
        for r in out:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    return out


def strict_prompt(r: dict) -> str:
    m = json.loads(r["messages"])
    prompt = "\n".join(f"[{x['role']}] {x['content']}" for x in m[:-1])
    a = m[-1]
    answer = ("TOOL CALL: " + json.dumps(a["tool_calls"][0]["function"], ensure_ascii=False)) if a.get("tool_calls") \
        else a.get("content", "")
    tools = json.loads(r.get("tools") or "[]")
    tools_txt = ("=== TOOLS AVAILABLE ===\n" + json.dumps([t["function"] for t in tools], ensure_ascii=False)[:6000]
                 + "\n") if tools else ""
    return STRICT.format(prompt=prompt[:12000], tools=tools_txt, answer=answer[:12000])


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tools-n", type=int, default=650)
    ap.add_argument("--cap-usd", type=float, default=0.3)
    ap.add_argument("--workers", type=int, default=12)
    args = ap.parse_args()
    stats = collections.Counter()

    tools_rows = [json.loads(l) for l in open(TOOLS_V2, encoding="utf-8")] if TOOLS_V2.exists() else \
        regen_tools(args.tools_n, args.cap_usd)
    stats["tools_regenerated"] = len(tools_rows)
    pool = [json.loads(l) for l in open(DATA / "retention_v2.jsonl", encoding="utf-8")]
    pool = [r for r in pool if r["subset"] != "retention/tools"]          # old schemas: replaced by tools_rows
    pool += [json.loads(l) for l in open(DATA / "retention_toolcalls.jsonl", encoding="utf-8")]
    pool += tools_rows
    stats["pool"] = len(pool)

    kept, seen, seen_head, seen_reason = [], set(), set(), set()
    for r in pool:
        m = json.loads(r["messages"])
        user = re.sub(r"\W+", " ", next((x["content"] for x in m if x["role"] == "user"), "")).strip().lower()
        head = " ".join(user.split()[:12])                  # near-duplicates: same opening words
        a = m[-1]
        reason = (a.get("content") or "").strip().lower() if a.get("tool_calls") else ""
        if user in seen or (r["subset"] == "retention/tool_calls" and head in seen_head):
            stats["drop_duplicate_prompt"] += 1
            continue
        if reason and reason in seen_reason:
            stats["drop_duplicate_reasoning"] += 1
            continue
        why = det_filter(r)
        if why:
            stats["drop_" + why] += 1
            continue
        seen.add(user)
        seen_head.add(head)
        if reason:
            seen_reason.add(reason)
        if r["subset"] == "retention/if_chat":
            r["license"] = "odc-by"
        kept.append(r)

    done = {}
    if VERDICTS.exists():
        for line in open(VERDICTS, encoding="utf-8"):
            d = json.loads(line)
            if d.get("ok") is not None:
                done[d["key"]] = d
    pools = J.make_pools()
    todo = [r for r in kept if r["subset"] != "retention/math" and key_of(r) not in done]
    lock = threading.Lock()

    def judge(r):
        msgs = [{"role": "user", "content": strict_prompt(r)}]
        verdict, used = None, None
        for attempt in range(3):
            try:
                used, rep = pools[0 if attempt == 0 else 1].chat(msgs, seed=attempt, tries=3)
                verdict = extract_json(rep.content)
                if isinstance(verdict, list):
                    verdict = next((x for x in verdict if isinstance(x, dict)), None)
                if isinstance(verdict, dict):
                    break
                verdict = None
            except Exception:
                verdict = None
        ok = None if verdict is None else all(bool(verdict.get(k)) for k in ("correct", "follows", "complete"))
        return {"key": key_of(r), "ok": ok, "verdict": verdict, "judge": used}

    with open(VERDICTS, "a", encoding="utf-8") as f, ThreadPoolExecutor(args.workers) as ex:
        for res in ex.map(judge, todo):
            with lock:
                f.write(json.dumps(res, ensure_ascii=False) + "\n")
                f.flush()
            if res["ok"] is not None:
                done[res["key"]] = res
    final = []
    for r in kept:
        if r["subset"] == "retention/math":
            final.append(r)
            continue
        d = done.get(key_of(r))
        if d and d["ok"] is True:
            final.append(r)
        else:
            stats["drop_strict_judge" if d and d["ok"] is False else "drop_unjudged"] += 1
    with open(OUT, "w", encoding="utf-8") as f:
        for r in final:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    stats["final"] = len(final)
    print(dict(stats))
    print(dict(collections.Counter(r["subset"] for r in final)), f"spent ~${LLM.spent_usd:.3f}")


if __name__ == "__main__":
    main()
