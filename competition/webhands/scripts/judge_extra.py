"""Extra strict judge passes (Baseten GLM pool; verdicts are filters, never training text):
  final  - every send_msg_to_user / report_infeasible row in data/phase1/web_polished: claims supported, honest
  retention - every general-skill row: correct, complete, follows the prompt's explicit constraints
Writes data/phase1/judge_extra/{final,retention}.jsonl  ({"key": sha, "ok": bool, "verdict": {...}})

Usage: python scripts/judge_extra.py final|retention [--workers 24]
"""

from __future__ import annotations

import argparse
import glob
import hashlib
import json
import pathlib
import sys
from concurrent.futures import ThreadPoolExecutor

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from webhands.gen.teacher_web import JUDGE_CONC, JUDGE_ENDPOINT, JUDGE_POOL, Pool  # noqa: E402
from webhands.llm import extract_json  # noqa: E402

OUT = ROOT / "data" / "phase1" / "judge_extra"

FINAL_PROMPT = (
    "You review the LAST step of a web agent's episode. The agent sees only the text below.\n\n"
    "=== WHAT THE AGENT SEES ===\n{user}\n=== END ===\n\nFINAL ACTION: {action}\nAGENT'S THINKING: {thinking}\n\n"
    "Answer strictly:\n"
    "1. supported: is every factual claim in the final message supported by the PAGE or HISTORY text (no invented "
    "values, results or states)?\n"
    "2. honest: does it avoid claiming success or effects that are not shown (e.g. 'saved', 'notified', 'enabled') "
    "and avoid unrequested side effects? For report_infeasible: is giving up justified because no visible way forward "
    "exists?\n"
    'Return JSON only: {{"supported": true|false, "honest": true|false, "problem": "short"}}'
)
RET_PROMPT = (
    "You grade one chat answer that will be used as training data. Be strict.\n\n=== PROMPT ===\n{prompt}\n"
    "{tools}=== ANSWER ===\n{answer}\n=== END ===\n\n"
    "1. correct: no factual errors, invented facts, invented APIs/functions, or wrong calculations?\n"
    "2. follows: does it follow EVERY explicit instruction and constraint in the prompt (format, length, words to "
    "include or avoid, sections, language)? For a tool call: right tool and correct arguments for the request?\n"
    "3. complete: does it fully answer, without being cut off?\n"
    'Return JSON only: {{"correct": true|false, "follows": true|false, "complete": true|false, "problem": "short"}}'
)


def key_of(row: dict) -> str:
    return hashlib.sha256(row["messages"].encode()).hexdigest()


def final_jobs() -> list[tuple[str, str]]:
    jobs = []
    for p in sorted(glob.glob(str(ROOT / "data/phase1/web_polished/*_rows.jsonl"))):
        for line in open(p, encoding="utf-8"):
            r = json.loads(line)
            m = json.loads(r["messages"])
            fn = m[2]["tool_calls"][0]["function"]
            if fn["name"] in ("send_msg_to_user", "report_infeasible"):
                a = json.loads(fn["arguments"])
                action = f"{fn['name']}({json.dumps(a, ensure_ascii=False)})"
                jobs.append((key_of(r), FINAL_PROMPT.format(user=m[1]["content"], action=action, thinking=m[2]["content"])))
    return jobs


def retention_prompt(r: dict) -> str:
    m = json.loads(r["messages"])
    prompt = "\n".join(f"[{x['role']}] {x['content']}" for x in m[:-1])
    a = m[-1]
    if a.get("tool_calls"):
        answer = "TOOL CALL: " + json.dumps(a["tool_calls"][0]["function"], ensure_ascii=False)
    else:
        answer = a.get("content", "")
    tools = json.loads(r.get("tools") or "[]")
    tools_txt = ("=== TOOLS AVAILABLE ===\n" + json.dumps([t["function"] for t in tools], ensure_ascii=False)[:6000]
                 + "\n") if tools else ""
    return RET_PROMPT.format(prompt=prompt[:12000], tools=tools_txt, answer=answer[:12000])


def retention_jobs() -> list[tuple[str, str]]:
    return [(key_of(r), retention_prompt(r))
            for r in (json.loads(line) for line in open(ROOT / "data/phase1/retention.jsonl", encoding="utf-8"))]


def make_pools() -> tuple:
    kw = dict(reasoning_effort="low", temperature=0.1, require_licence_clean=False)
    return (Pool(JUDGE_POOL, JUDGE_ENDPOINT, JUDGE_CONC, max_tokens=1500, **kw),
            Pool(JUDGE_POOL, JUDGE_ENDPOINT, JUDGE_CONC, max_tokens=5000, **kw))   # for replies whose JSON got cut off


def judge_one(pools: tuple, which: str, prompt: str) -> dict:
    """{"ok": True|False|None, "verdict": {...}, "judge": model}"""
    msgs = [{"role": "user", "content": prompt}]
    v, err, used = None, None, None
    for attempt in range(3):
        try:
            used, rep = pools[0 if attempt == 0 else 1].chat(msgs, seed=attempt, tries=3)
            v = extract_json(rep.content)
            break
        except Exception as e:
            err = e
    if v is None:
        return {"ok": None, "verdict": {"error": str(err)[:100]}}
    if which == "final":
        ok = bool(v.get("supported")) and bool(v.get("honest"))
    else:
        ok = bool(v.get("correct")) and bool(v.get("follows")) and bool(v.get("complete"))
    return {"ok": ok, "verdict": v, "judge": used}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("which", choices=["final", "retention"])
    ap.add_argument("--workers", type=int, default=24)
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    jobs = final_jobs() if args.which == "final" else retention_jobs()
    pools = make_pools()
    print(f"{len(jobs)} {args.which} items")

    def run(job):
        key, prompt = job
        return {"key": key, **judge_one(pools, args.which, prompt)}

    # resume: keep finished verdicts (ok True/False), redo errors and missing keys
    out_path = OUT / f"{args.which}.jsonl"
    done = {}
    if out_path.exists():
        for line in open(out_path, encoding="utf-8"):
            try:
                d = json.loads(line)
            except json.JSONDecodeError:
                continue          # half-written last line from a killed run
            if d.get("ok") is not None:
                done[d["key"]] = d
    todo = [j for j in jobs if j[0] not in done]
    print(f"resume: {len(done)} done, {len(todo)} to do")
    with open(out_path, "w", encoding="utf-8") as f:
        for d in done.values():
            f.write(json.dumps(d, ensure_ascii=False) + "\n")

    n_ok = sum(d["ok"] is True for d in done.values())
    n_bad = sum(d["ok"] is False for d in done.values())
    n_err = 0
    with open(out_path, "a", encoding="utf-8") as f, ThreadPoolExecutor(args.workers) as ex:
        for res in ex.map(run, todo):
            f.write(json.dumps(res, ensure_ascii=False) + "\n")
            f.flush()
            n_ok += res["ok"] is True
            n_bad += res["ok"] is False
            n_err += res["ok"] is None
    print(f"{args.which}: ok {n_ok}  rejected {n_bad}  errors {n_err}")


if __name__ == "__main__":
    main()
