# WebHands: data pipeline and eval

WebHands post-trains `openai/gpt-oss-20b` with Halo SFT into a text-only web agent. At each step the model reads
the task, its earlier steps and the page as an accessibility tree, writes one short reason and calls one BrowserGym
action. This folder holds the code that built the training data and the eval harness.

- Dataset: https://huggingface.co/datasets/nikkuisgoodboy/webhands-phase1 (card and licence notice there)
- Track: `ft-gpt-oss`
- [Research writeup](https://research-replay-atlas.lovable.app/) · [Lovable site source](https://github.com/imthegoodboy/research-replay-atlas)

## Licensing

The standalone WebHands code, recipes, research inputs, coding-agent exports and original writeup materials are released under [Apache 2.0](../../APACHE-2.0.txt). Halo and its derivatives retain the [Halo license](../../LICENSE). The trained model follows the base model license. The [dataset notice](https://huggingface.co/datasets/nikkuisgoodboy/webhands-phase1/blob/main/NOTICE.md) lists third-party materials and their terms.

## Evaluation evidence

From the checkout root, run `python competition/webhands/research/verify_outcomes.py` to recompute the supplemental scores, paired gains and losses, and exact paired tests. The verifier reads the recorded per-task outcomes and uses only the Python standard library. [Paired task outcomes](research/paired-outcomes.json)

The [offline GRPO recipe](research/offline-grpo/README.md) rebuilds the training split from the public Phase 1 data and [supplemental inputs](https://huggingface.co/datasets/nikkuisgoodboy/webhands-offline-grpo). It includes a CPU verification command.

The [coding-agent archive](https://huggingface.co/datasets/nikkuisgoodboy/webhands-agent-trajectories) contains partial session exports from Claude Code, Codex and Mistral Vibe. It covers data sampling, training reviews, workflow design, checkpoint selection and reward verification. The archive excludes sensitive turns and raw third-party web samples. Each JSONL file pairs tool calls with results by local call number. The [pinned download](https://huggingface.co/datasets/nikkuisgoodboy/webhands-agent-trajectories/resolve/51d91cd74bab12a036abbd9bee1bff6bf6cc6a5e/trajectories.tar.gz) has SHA-256 `d10d4369a769ed61e654e7f66bfa30800591f646949f15f9fb57937cc79c54be`.

The submission selects step 380. Both step 380 and step 765 solved 0/160 episodes on new CareBook and MedMart tasks. The two offline GRPO models solved fewer development tasks than their shared SFT parent. The supplemental results also cover live websites, simulated label loss and spoken-style goals, and four general-skill subsets at two reasoning efforts. [Checkpoint, RL and supplemental results](evaluation-results.json) · [Three-seed submission measurements](phase1-same-job-evidence.json)

## Layout

| Path | What it does |
|---|---|
| `webhands/webfmt.py` | The prompt format, shared by training and eval: system prompt, 15 tool schemas, `render_user` |
| `webhands/pageclean.py` | One page and history cleaner, used by the training rows and by every eval path |
| `webhands/public/` | Converters: WebChain v2, Mind2Web, Go-Browse to one accessibility-tree format |
| `webhands/env.py`, `webhands/tasks/`, `webhands/ui.py` | The practice sites (a bank and a webmail) with a scripted expert |
| `webhands/gen/teacher_web.py` | Teacher (DeepSeek V4.1-Flash-1017) writes each step's reasoning; GLM judges check it |
| `webhands/gen/build_web.py`, `build_env_web.py` | Build rows from converted trajectories and from the practice sites |
| `webhands/gen/polish.py` | Cleans built rows and drops steps that teach something wrong |
| `webhands/gen/retention.py`, `retention_toolcalls.py` | General-skill rows: gpt-oss-20b answers prompts itself |
| `webhands/gen/assemble.py` | Final set: judge filters, decontamination, caps, split, stats, NOTICE |
| `scripts/` | Judge passes, Go-Browse goal relabelling, audits, contamination check, dataset card |
| `eval/` | The eval harness (practice sites, Mind2Web offline, MiniWoB++): see `eval/README.md` |

## Rebuilding the dataset

API keys are read from `~/.halo.env` (`BASETEN_API_KEY` for the teacher and judges, `OPENROUTER_API_KEY` for
gpt-oss-20b). Every model call is cached on disk, so a rerun only pays for calls it has not made.

```bash
pip install -r requirements.txt
python scripts/fetch_public_raw.py && python scripts/convert_public.py     # download and convert the sources
python -m webhands.gen.build_web --source webchain --plan data/public/raw/webchain/plan_1800.json --name webchain
python -m webhands.gen.build_web --source clean --file data/public/clean/mind2web_train.jsonl --name mind2web
python scripts/gobrowse_relabel.py                                       # new Go-Browse goals from the actions
python -m webhands.gen.build_web --source clean --file data/public/clean/gobrowse_qwen_relabeled.jsonl --name gobrowse
python -m webhands.gen.build_env_web                                     # practice-site episodes
python -m webhands.gen.polish
python scripts/judge_extra.py final && python scripts/judge_actions.py
python -m webhands.gen.retention && python -m webhands.gen.retention_toolcalls && python scripts/retention_final.py
python -m webhands.gen.assemble --web "data/phase1/web_polished/*_rows.jsonl" --retention data/phase1/retention_final.jsonl
python scripts/audit_final.py && python scripts/contamination.py && python scripts/verify_fixes.py
```

## Training format

`scripts/check_train_format.py` runs Halo's own SFT data path on real rows and decodes the trained tokens. With
`chat_template: jinja-templates/gpt-oss/gpt-oss-harmony.jinja`, `force_chat_template: true` and
`assistant_message_template: "<|start|>assistant"`, each agent row trains its reasoning plus the tool call and
nothing from the prompt.

## Training on Hugging Face Jobs

`configs/gptoss-20b-webhands-lora.yaml` is the run: LoRA r64 on attention and Halo's grouped expert LoRA, one
H200, 2 epochs over the dataset above. `scripts/hf_job.py` submits it from the competition-branch code (the
image's Halo 1.3.0 would not train the reasoning). It prints its plan unless `--go` is given:

```bash
python competition/webhands/scripts/hf_job.py check --go   # CPU, minutes: the format check on the real config
python competition/webhands/scripts/hf_job.py train --go   # one H200: check, train, upload the merged model
```
