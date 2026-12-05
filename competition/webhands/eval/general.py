"""General-skills check: does web-agent training keep the model's general abilities? Run on the base model and on
the fine-tuned one with the same settings and seeds.

  gsm8k  grade-school math, GSM8K *test* split (training used only the train split): exact final number
  mmlu   knowledge, MMLU-Pro test split: the letter of the correct option

Writes <out>/<model-slug>_seed<N>_general.json.
Usage: python eval/general.py --model M --seed N [--base-url URL] [--gsm8k 250] [--mmlu 250] [--out DIR]
"""

from __future__ import annotations

import argparse
import json
import random
import re
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pyarrow.parquet as pq
from huggingface_hub import hf_hub_download
from openai import OpenAI

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import default_base_url  # noqa: E402

LETTERS = "ABCDEFGHIJ"


def gsm8k_items(n: int, seed: int) -> list[dict]:
    p = hf_hub_download("openai/gsm8k", "main/test-00000-of-00001.parquet", repo_type="dataset")
    rows = pq.read_table(p).to_pylist()
    random.Random(f"gsm8k|{seed}").shuffle(rows)
    return [{"q": r["question"], "gold": r["answer"].split("####")[-1].strip().replace(",", "")} for r in rows[:n]]


def mmlu_items(n: int, seed: int) -> list[dict]:
    p = hf_hub_download("TIGER-Lab/MMLU-Pro", "data/test-00000-of-00001.parquet", repo_type="dataset")
    rows = pq.read_table(p).to_pylist()
    random.Random(f"mmlu|{seed}").shuffle(rows)
    out = []
    for r in rows[:n]:
        opts = "\n".join(f"{LETTERS[i]}. {o}" for i, o in enumerate(r["options"]))
        out.append({"q": f"{r['question']}\n\n{opts}", "gold": r["answer"], "category": r.get("category", "")})
    return out


def final_number(text: str) -> str | None:
    nums = re.findall(r"-?\d[\d,]*\.?\d*", (text or "").replace("$", ""))
    return nums[-1].replace(",", "").rstrip(".") if nums else None


def same_number(a: str | None, b: str) -> bool:
    try:
        return a is not None and abs(float(a) - float(b)) < 1e-6
    except ValueError:
        return False


def letter(text: str) -> str | None:
    """The chosen option letter. Options run A-J, so a bare 'I' (the pronoun) must not count: only explicit forms."""
    t = (text or "").replace("*", "").strip()
    pats = [r"[Aa]nswer(?: is)?:?\s*\(?([A-J])\)?(?![A-Za-z])(?!\s*[a-z])",  # "the answer is (C)", "Answer: I"
            r"\b(?:option|choice)\s*\(?([A-J])\)?(?![A-Za-z])",  # "option D"
            r"^\(?([A-J])\)?(?:[.):]|$)",                         # "B", "B. Paris", "(B)" at the start
            r"^\s*\(?([A-J])\)?\s*$"]                             # a line holding only the letter
    for p in pats:
        hits = re.findall(p, t, re.M | re.I if "option" in p else re.M)
        if hits:
            return hits[-1].upper()
    hits = re.findall(r"\(([A-J])\)", t)                          # last "(X)" anywhere
    return hits[-1] if hits else None


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--base-url", default=default_base_url())
    ap.add_argument("--gsm8k", type=int, default=250)
    ap.add_argument("--mmlu", type=int, default=250)
    ap.add_argument("--reasoning-effort", default="medium")
    ap.add_argument("--max-tokens", type=int, default=4096)
    ap.add_argument("--concurrency", type=int, default=32)
    ap.add_argument("--out", default=str(Path(__file__).resolve().parent / "results"))
    args = ap.parse_args()
    client = OpenAI(base_url=args.base_url, api_key="EMPTY", timeout=600, max_retries=3)
    lock = threading.Lock()

    def ask(prompt: str, k: int) -> str:
        r = client.chat.completions.create(
            model=args.model, messages=[{"role": "user", "content": prompt}], temperature=1.0, top_p=1.0,
            max_tokens=args.max_tokens, seed=args.seed * 100003 + k,
            extra_body={"reasoning_effort": args.reasoning_effort})
        return r.choices[0].message.content or ""

    tasks = []
    for i, it in enumerate(gsm8k_items(args.gsm8k, args.seed)):
        tasks.append(("gsm8k", i, it, it["q"] + "\n\nGive the final answer as a number on the last line."))
    for i, it in enumerate(mmlu_items(args.mmlu, args.seed)):
        tasks.append(("mmlu", 10_000 + i, it, it["q"] + "\n\nAnswer with the letter of the correct option."))
    results = {"gsm8k": [], "mmlu": []}
    t0 = time.time()

    def run(task):
        bench, k, it, prompt = task
        try:
            ans = ask(prompt, k)
            ok = same_number(final_number(ans), it["gold"]) if bench == "gsm8k" else letter(ans) == it["gold"]
            err = None
        except Exception as e:                       # an API failure counts as wrong, and is reported
            ok, err = False, f"{type(e).__name__}: {str(e)[:120]}"
        with lock:
            results[bench].append({"ok": ok, "error": err})

    with ThreadPoolExecutor(args.concurrency) as ex:
        list(ex.map(run, tasks))
    summary = {"model": args.model, "seed": args.seed, "reasoning_effort": args.reasoning_effort,
               "wall_min": round((time.time() - t0) / 60, 2)}
    for b, rows in results.items():
        n = len(rows)
        summary[b] = {"accuracy": round(100 * sum(r["ok"] for r in rows) / max(n, 1), 1), "n": n,
                      "api_errors": sum(1 for r in rows if r["error"])}
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    slug = re.sub(r"[^A-Za-z0-9._-]+", "_", args.model)
    path = out / f"{slug}_seed{args.seed}_general.json"
    path.write_text(json.dumps(summary, indent=1), encoding="utf-8")
    print(f"== general: GSM8K {summary['gsm8k']['accuracy']}% (n={summary['gsm8k']['n']}), "
          f"MMLU-Pro {summary['mmlu']['accuracy']}% (n={summary['mmlu']['n']}) -> {path}", flush=True)


if __name__ == "__main__":
    main()
