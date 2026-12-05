"""Retention: general tool CALLING (When2Call's SFT split only teaches when not to call a tool).

Prompts and tool schemas come from glaiveai/glaive-function-calling-v2 (Apache-2.0): single-turn requests whose
reference answer is a function call, at most one prompt per function name for diversity. gpt-oss-20b answers each
prompt itself (self-distillation, same settings as webhands/gen/retention.py). A row is kept only if the model calls
the same function as the reference with valid JSON arguments that include every required parameter, and the strict
retention judge (scripts/judge_extra.py) passes it.

Usage: python -m webhands.gen.retention_toolcalls [--n 700] [--cap-usd 0.3]
  -> data/phase1/retention_toolcalls.jsonl (judge-passed rows only)
"""

from __future__ import annotations

import argparse
import json
import pathlib
import random
import re
import sys
import threading
from concurrent.futures import ThreadPoolExecutor

from huggingface_hub import hf_hub_download

from webhands.gen import retention as R
from webhands.llm import LLM

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))
import judge_extra as J  # noqa: E402

SOURCE = "glaiveai/glaive-function-calling-v2"
OUT = ROOT / "data" / "phase1" / "retention_toolcalls.jsonl"
LOG = ROOT / "data" / "phase1" / "judge_extra" / "retention_toolcalls.jsonl"
FIRST_TURN = re.compile(r"^USER: (.*?)\n+ASSISTANT: <functioncall> (.*?)<\|endoftext\|>", re.S)
REF_NAME = re.compile(r'"name":\s*"([^"]+)"')


def parse_functions(system: str) -> list[dict]:
    if "Use them if required -" not in system:
        return []
    text = system.split("Use them if required -", 1)[1]
    dec, i, out = json.JSONDecoder(), 0, []
    while True:
        j = text.find("{", i)
        if j < 0:
            break
        try:
            obj, i = dec.raw_decode(text, j)
        except json.JSONDecodeError:
            return []
        if not isinstance(obj, dict) or "name" not in obj:
            return []
        out.append(obj)
    return out


def prompts(n: int) -> list[dict]:
    p = hf_hub_download(SOURCE, "glaive-function-calling-v2.json", repo_type="dataset")
    data = json.load(open(p, encoding="utf-8"))
    rng = random.Random("webhands-retention-toolcalls-v1")
    rng.shuffle(data)
    seen, items = set(), []
    for r in data:
        m = FIRST_TURN.match(r["chat"])
        if not m:
            continue
        user, call = m.group(1).strip(), m.group(2)
        # single-turn only: the lazy match can run past an earlier text-only ASSISTANT turn into a later USER turn
        if "ASSISTANT:" in user or "FUNCTION RESPONSE" in user or "<|" in user:
            continue
        ref = REF_NAME.search(call)
        fns = parse_functions(r["system"])
        if not ref or not fns or not user or len(user) > 2000:
            continue
        name = ref.group(1)
        if name in seen or name not in {f["name"] for f in fns}:
            continue
        seen.add(name)
        tools = [{"type": "function", "function": {"name": f["name"], "description": f.get("description", ""),
                                                   "parameters": R._fix_schema(f.get("parameters") or {})}}
                 for f in fns]
        items.append({"messages": [{"role": "user", "content": user}], "tools": tools, "ref_tool": True,
                      "ref_name": name})
        if len(items) >= n:
            break
    return items


def call_ok(row: dict, it: dict) -> bool:
    asst = json.loads(row["messages"])[-1]
    fn = asst["tool_calls"][0]["function"]
    if fn["name"] != it["ref_name"]:
        return False
    args = json.loads(fn["arguments"])
    if not isinstance(args, dict):
        return False
    schema = next(t["function"]["parameters"] for t in it["tools"] if t["function"]["name"] == fn["name"])
    return all(k in args for k in schema.get("required", []))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=700)
    ap.add_argument("--cap-usd", type=float, default=0.3)
    ap.add_argument("--workers", type=int, default=12)
    args = ap.parse_args()
    items = prompts(args.n)
    print(f"{len(items)} prompts ({len({i['ref_name'] for i in items})} distinct functions)")
    pools = J.make_pools()
    log = open(LOG, "w", encoding="utf-8")
    lock = threading.Lock()

    def work(job):
        idx, it = job
        if LLM.spent_usd >= args.cap_usd:
            return None, "capped"
        row = R.distill("tools", it, 5_000_000 + idx)   # same filters as retention.py: must call, valid JSON args
        if row is None:
            return None, "no_call"
        if not call_ok(row, it):
            return None, "wrong_call"
        row.update(source=SOURCE, license="apache-2.0", subset="retention/tool_calls")
        v = J.judge_one(pools, "retention", J.retention_prompt(row))
        with lock:
            log.write(json.dumps({"key": J.key_of(row), "ref": it["ref_name"], **v}, ensure_ascii=False) + "\n")
        return (row, "ok") if v["ok"] is True else (None, "judge_rejected" if v["ok"] is False else "judge_error")

    stats: dict = {}
    kept = []
    with ThreadPoolExecutor(args.workers) as ex:
        for row, status in ex.map(work, list(enumerate(items))):
            stats[status] = stats.get(status, 0) + 1
            if row:
                kept.append(row)
    log.close()
    with open(OUT, "w", encoding="utf-8") as f:
        for r in kept:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"kept {len(kept)} -> {OUT.name}; {stats}; spent ~${LLM.spent_usd:.3f}")


if __name__ == "__main__":
    main()
