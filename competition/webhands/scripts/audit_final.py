"""Audit the assembled Phase 1 dataset. Exit code 1 on any hard failure.

Usage: python scripts/audit_final.py [data/phase1/final]
"""

from __future__ import annotations

import collections
import json
import pathlib
import re
import statistics
import sys

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from webhands.content_spec import WEB_TOOLS_SPEC  # noqa: E402

SECRET = re.compile(r"sk-or-v1-[A-Za-z0-9]{20,}|sk-proj-[A-Za-z0-9]{20,}|sk-ant-[A-Za-z0-9-]{20,}|hf_[A-Za-z0-9]{30,}|"
                    r"\b[A-Za-z0-9]{8}\.[A-Za-z0-9]{32,}\b")
LEAK = re.compile(r"\b(hint|oracle|teacher|the correct action|i was told|ground truth|training data|\(dry\))\b", re.I)
SELF = re.compile(r"\b(claude|anthropic|chatgpt|as an ai|language model)\b", re.I)
SPECIAL_TOK = re.compile(r"<\|[a-z_]+\|>")


def main() -> None:
    d = pathlib.Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "data/phase1/final"
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained("openai/gpt-oss-20b")
    hard = []
    for split in ("train", "val"):
        rows = [json.loads(l) for l in open(d / f"{split}.jsonl", encoding="utf-8")]
        lens, think_words, opens = [], [], collections.Counter()
        thinks = collections.Counter()
        kinds = collections.Counter()
        for i, r in enumerate(rows):
            msgs = json.loads(r["messages"])
            tools = json.loads(r["tools"]) if r.get("tools") else []
            agent = r.get("traj_id") != "retention"
            kinds["agent" if agent else "retention"] += 1
            roles = [m["role"] for m in msgs]
            a = msgs[-1]
            if roles[-1] != "assistant":
                hard.append(f"{split}#{i}: last message not assistant")
                continue
            if agent:
                if roles != ["system", "user", "assistant"] or not a.get("tool_calls"):
                    hard.append(f"{split}#{i}: agent row shape {roles}")
                    continue
                fn = a["tool_calls"][0]["function"]
                if fn["name"] not in WEB_TOOLS_SPEC:
                    hard.append(f"{split}#{i}: unknown tool {fn['name']}")
                args = json.loads(fn["arguments"])
                missing = [p for p in WEB_TOOLS_SPEC.get(fn["name"], {}).get("params", {}) if p not in args]
                if missing:
                    hard.append(f"{split}#{i}: {fn['name']} missing {missing}")
                th = a.get("content", "")
                if not th.strip():
                    hard.append(f"{split}#{i}: empty reasoning")
                if LEAK.search(th):
                    hard.append(f"{split}#{i}: leak '{LEAK.search(th).group(0)}' in reasoning")
                for txt in (th, fn["arguments"]):        # AI words are fine when the page itself shows them
                    hit = SELF.search(txt)
                    if hit and hit.group(0).lower() not in msgs[1]["content"].lower():
                        hard.append(f"{split}#{i}: self/AI mention '{hit.group(0)}'")
                think_words.append(len(th.split()))
                thinks[th] += 1
                opens[" ".join(re.findall(r"[A-Za-z']+", th)[:3]).lower()] += 1
            text = r["messages"] + r.get("tools", "")
            if SECRET.search(text):
                hard.append(f"{split}#{i}: possible secret")
            for m in msgs:                               # special-token text gets parsed as a real control token
                s = (m.get("content") or "") + (m.get("thinking") or "")
                if SPECIAL_TOK.search(s):
                    hard.append(f"{split}#{i}: special token text {SPECIAL_TOK.search(s).group(0)} in {m['role']}")
            if not agent and any(re.search(r"^(USER|ASSISTANT|SYSTEM): ", m.get("content") or "", re.M)
                                 for m in msgs if m["role"] == "user"):
                hard.append(f"{split}#{i}: transcript pasted into a user turn")
            # exact token length with the gpt-oss template
            for m in msgs:
                for tc in m.get("tool_calls") or []:
                    tc["function"]["arguments"] = json.loads(tc["function"]["arguments"])
            kw = {"reasoning_effort": r.get("reasoning_effort") or "low"}
            try:
                rendered = tok.apply_chat_template(msgs, tools=tools or None, tokenize=False, **kw)
                lens.append(len(tok(rendered, add_special_tokens=False)["input_ids"]))
            except Exception as err:
                hard.append(f"{split}#{i}: render error {str(err)[:60]}")
        lens.sort()
        over = sum(1 for x in lens if x > 8192)
        print(f"\n== {split}: {len(rows)} rows {dict(kinds)}")
        print(f"tokens: median {statistics.median(lens)}  p90 {lens[int(len(lens)*0.9)]}  p99 {lens[int(len(lens)*0.99)]}  "
              f"max {lens[-1]}  over 8192: {over}")
        if think_words:
            tw = sorted(think_words)
            print(f"reasoning words: median {statistics.median(tw)}  p10 {tw[len(tw)//10]}  p90 {tw[int(len(tw)*0.9)]}")
            dup = sum(c - 1 for c in thinks.values() if c > 1)
            print(f"distinct reasoning texts: {len(thinks)} / {len(think_words)}  (repeats: {dup})")
            print("most common openings:", ", ".join(f"'{k}' {v}" for k, v in opens.most_common(6)))
        if over:
            hard.append(f"{split}: {over} rows over 8192 tokens")
    if hard:
        print(f"\nHARD FAILURES ({len(hard)}):")
        for h in hard[:25]:
            print(" -", h)
        sys.exit(1)
    print("\naudit passed")


if __name__ == "__main__":
    main()
