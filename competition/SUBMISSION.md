# Submission

<!-- One page at most. This file says in words what submission.yaml says in fields, so keep the two in step:
update this file in the same commit as the manifest, and state no number here that the manifest does not hold. -->

## Track

- Track: ft-gpt-oss
- Model: openai/gpt-oss-20b
- Category (optimization tracks): <!-- data-processing | tokenization | sft-step-time | async-rl | weight-sync | other -->
- Reference row (optimization tracks): <!-- the row ID, the same value as extra.reference_row in submission.yaml -->
- Best-use tracks: Baseten, OpenRouter, White Circle and Lovable
- Team lead: @imthegoodboy
- [Research writeup](https://research-replay-atlas.lovable.app/) / [Lovable site source](https://github.com/imthegoodboy/research-replay-atlas) / [73 recorded task replays](https://nikkuisgoodboy-webhands-report.static.hf.space/#replay)
- [Competition announcement on X](https://x.com/nikkuuaa/status/2131432106387743139)
- Branch of the public fork that holds the final code: work

## What changed and why

WebHands post-trains `openai/gpt-oss-20b` with Halo LoRA SFT into a text-only web agent: at every step it reads the
page as a BrowserGym accessibility tree and acts with one tool call. Halo itself is unchanged; the work is the data and
the recipe in `competition/webhands`. The data converts human and agent web trajectories (WebChain v2, Mind2Web
train, Go-Browse) and our own practice sites to one page format, adds per-step reasoning written by a teacher model
and checked by judges from another model family, and keeps a small share of general-skill rows that gpt-oss-20b
answered itself. The recipe keeps the attention sinks live and the router frozen. The retention rows aim to preserve
general skills, but the measured scores do not show full retention.

## Result

Stock and step 380 ran in one H200 job at seeds 0, 1 and 2. The table gives mean percentages across the three seeds. The MiniWoB++ environment error rate pools policy steps. [Per-seed results and source hashes](webhands/phase1-same-job-evidence.json)

| Metric | Stock | Step 380 |
|---|---:|---:|
| Simulated practice-site full-task completion | 60.27 | 86.30 |
| Practice sites, 12 held-out tasks from two workflows | 44.47 | 94.47 |
| Mind2Web next-step success: cross-task | 16.00 | 35.67 |
| Mind2Web next-step success: cross-website | 15.67 | 30.37 |
| Mind2Web next-step success: cross-domain | 22.23 | 42.03 |
| MiniWoB++ completion | 34.57 | 34.77 |
| No valid action after retry (lower is better) | 0.53 | 0.05 |
| MiniWoB++ environment errors per policy step (lower is better) | 5.37 | 13.93 |
| GSM8K test accuracy | 96.00 | 95.33 |
| MMLU-Pro test accuracy | 71.47 | 70.40 |

## How to reproduce

From the submission checkout, use `finetune.eval_command`: `bash competition/webhands/eval/judge_eval.sh --model MODEL --seed SEED`.
Run each of the two model IDs separately with the same seeds. Use one H200 on Halo's vLLM image
(`public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.0`). The wrapper installs its pinned dependencies,
prepares test data, and starts vLLM (or uses `VLLM_SERVER_URL`). For an exact pinned Hub revision, set
`WEBHANDS_MODEL_REVISION` and let the wrapper start a fresh server. Clear or change `WEBHANDS_WORK` between
rehearsals that repeat a model/seed, to prevent stale results.

Training: `python scripts/training/sft.py competition/webhands/configs/gptoss-20b-webhands-lora.yaml` on one H200.
The six full evaluator invocations took 77 minutes 14 seconds. Section 2 downloads a checksum-pinned evaluator and runs the original practice benchmark at all three seeds. It chooses stock on the recorded base commit and the pinned tuned model on the submission checkout. All four token-free runs completed. [Command, timings and results](webhands/research/practice-reproduction.json)

## What it builds on

The manifest credits the model, training framework, data, browser benchmarks and inference software. The dataset card records the source revisions, licences and transformations. [Training data and attribution](https://huggingface.co/datasets/nikkuisgoodboy/webhands-phase1)

## Limits

Mind2Web measures one action given the prior gold actions. The held-out practice subset repeats across seeds. MiniWoB++ completion changed by 0.20 percentage points, while the environment rejected a larger share of policy steps. Both general benchmark scores fell.

The [coding-agent sessions](https://huggingface.co/datasets/nikkuisgoodboy/webhands-agent-trajectories) are partial exports with sensitive content removed. The separate [offline GRPO study](webhands/research/offline-grpo/README.md) includes [public training inputs](https://huggingface.co/datasets/nikkuisgoodboy/webhands-offline-grpo).

## Acknowledgment

<!-- Filled once per participant, after reading the Competition Terms and the README of this branch. -->

- Rules read and accepted by: @imthegoodboy, 2026-12-05
