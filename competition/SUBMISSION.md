# Submission

<!-- One page at most. This file says in words what submission.yaml says in fields, so keep the two in step:
update this file in the same commit as the manifest, and state no number here that the manifest does not hold. -->

## Track

- Track: ft-gpt-oss
- Model: openai/gpt-oss-20b
- Category (optimization tracks): <!-- data-processing | tokenization | sft-step-time | async-rl | weight-sync | other -->
- Reference row (optimization tracks): <!-- the row ID, the same value as extra.reference_row in submission.yaml -->
- Best-use tracks: <!-- modal, baseten, nebius, openrouter, firecrawl, lovable, white-circle, or none -->
- Team lead: @imthegoodboy
- Branch of the public fork that holds the final code: work

## What changed and why

WebHands post-trains `openai/gpt-oss-20b` with Halo LoRA SFT into a text-only web agent: at every step it reads the
page as a BrowserGym accessibility tree and acts with one tool call. Halo itself is unchanged; the work is the data and
the recipe in `competition/webhands`. The data converts human and agent web trajectories (WebChain v2, Mind2Web
train, Go-Browse) and our own practice sites to one page format, adds per-step reasoning written by a teacher model
and checked by judges from another model family, and keeps a small share of general-skill rows that gpt-oss-20b
answered itself. The recipe keeps the attention sinks live and the router frozen, so the model serves like the base
and keeps its general skills.

## Result

<!-- The headline number without and with your change, the unit, and the conditions that fix it: GPU type and
count, model, sequence length, batch size, seed, repeats. Then one line per measured point, slowdowns included. -->

## How to reproduce

```bash
bash competition/webhands/eval/judge_eval.sh --model nikkuisgoodboy/webhands-gptoss-20b --seed 0
```

One H200 on Halo's vLLM image (`public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.0`). The command installs its
pinned packages and Chromium, downloads the benchmark data and starts vLLM itself (or uses `VLLM_SERVER_URL`).
Training: `python scripts/training/sft.py competition/webhands/configs/gptoss-20b-webhands-lora.yaml` on one H200
(`competition/webhands/scripts/hf_job.py train` runs it on Hugging Face Jobs).

## What it builds on

<!-- Anyone else's published work you reused, with links, or "nothing". The same entries as builds_on. -->

## Limits

<!-- Where it does not help, what it costs, what you did not test. -->

## Acknowledgment

<!-- Filled once per participant, after reading the Competition Terms and the README of this branch. -->

- Rules read and accepted by: @imthegoodboy, 2026-12-05
