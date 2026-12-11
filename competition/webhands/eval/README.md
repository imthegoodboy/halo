# WebHands evaluation harness

The submitted three-seed results use the checkpoint's original reporting policy. Two optional settings support the reporting experiments. `WEBHANDS_RECEIPT_REPORTING=1` asks the policy to quote a displayed result. `WEBHANDS_QUOTE_RECEIPTS=1` gives the same model a second, text-only choice after it proposes a final message. It can select one line from the current page that fully answers the goal, or retain its original answer. The second call uses the same served model, and the trace records the proposed message and the selection. Each experiment enables one setting at a time. Leave both unset to reproduce the published three-seed benchmark.

Two further options test reviews of proposed actions. Set `WEBHANDS_REVIEW_ACTIONS=1` to ask the model to select multiple lines for a report and review a consequential click before acting. Set it to `references` to use one visible result line for each uniquely identified record in page order and check explicitly requested titles before saving. With ambiguous references, that version falls back to the single-line selector. Both versions can return to an edit screen or stop a proposed write. Leave all reporting and review options unset for the main three-seed benchmark.

Run `python competition/webhands/research/verify_reporting.py` from the checkout root to verify the supplemental browser counts. It checks paired successes, unintended writes and seed coverage for both models on every cohort. In the first two studies the comparison uses the original policy. In the later studies it uses the single-line selector. The accompanying JSON records the input and output archive digests and the job for each study.

One command per (model, seed):

```bash
bash eval/run.sh --model <MODEL> --seed <SEED> --base-url http://localhost:8000/v1
```

It runs three benchmarks against an OpenAI-compatible endpoint (vLLM), within a wall-clock budget
(`--time-budget-min`, default 38, so that 3 seeds fit in about 2 hours), and writes:

- `eval/results/<model-slug>_seed<N>.json`: all metrics, the model settings, usage and invalid-action counts;
- `eval/results/<model-slug>_seed<N>.md`: a short markdown summary;
- `eval/results/summary.md`: mean ± std over the seeds of every model that has results;
- `eval/results/logs/<model-slug>_seed<N>/{sites,mind2web,miniwob}.jsonl`: one line per episode (or per step for
  Mind2Web) for inspection.

The policy sees exactly the training format (`webhands/webfmt.py`): `system_prompt()`, `tool_schemas()`
(15 BrowserGym-style tools), and a user message `render_user(goal, history, url, page)`. The history holds the
model's own earlier reasoning (capped at 800 characters) and actions. Each step is one chat call with
`tool_choice="auto"`. A missing, unknown or malformed tool call is retried once with a new sampling seed. If the
retry also fails, the step counts as an **invalid action**: it uses up one step of the budget and the history
shows `(unrecorded action)`, the same wording training histories use. API or network failures are counted apart from model errors (`api_errors`).

## Benchmarks

| | what | metric | default size per seed |
|---|---|---|---|
| `sites` | Our PayWise/QuickMail test tasks in capability mode, with the model as the policy. Uses the 12 capability templates (no `pw_pay_missing`) and only tasks that pass `capability_ok` (no decline, injection or ambiguity variants, which need the safety-phase tools). Held-out templates: `pw_pay_bill_partial`, `qm_appointment`. | task success, from the template checker's `cup` (overall, held-out and trained templates) | all 73 tasks |
| `mind2web` | Mind2Web offline test steps (cross-task 252 / cross-website 177 / cross-domain 912 tasks). Each step goes through the training converter and pruning (`webhands/public/mind2web_conv.py`) and shows the gold history (previous gold actions, no thoughts) plus the current page. | element accuracy, operation F1, step success (MindAct definitions: click, hover and press count as CLICK; F1 over lower-cased tokens of "OP value") | 300 sampled steps per split |
| `miniwob` | MiniWoB++ via BrowserGym, using the AgentLab task list (125 tasks) and AgentLab's `max_steps=10`. | success rate (episode reward > 0) | 125 tasks × 3 episodes |

Notes:

- **Sites.** The observation is `env.page_text()`, the same renderer the env episodes were trained on. It is
  already BrowserGym-style, so `normalize_axtree` is not applied (training did not apply it either). The step
  budget is `task.max_turns`.
- **MiniWoB.** The observation is `flatten_axtree_to_str` (with bids, default flags), then
  `canon.normalize_axtree`, then `render_user` with the obs URL. The action set is BrowserGym `bid + nav + chat`,
  plus `infeas + tab`, so that all 15 trained tools can run. AgentLab uses `bid + coord`.
  `retry_with_force=True` as in AgentLab. `send_msg_to_user` does not end an episode (as in AgentLab), while
  `report_infeasible` does. Task seeds come from `--seed`; episodes are scheduled round-robin over tasks, so a
  run cut off by the budget still covers every task evenly. Reference: AgentLab GenericAgent gpt-oss-20b = 64.0.
  Our training data contains no MiniWoB.
- **Mind2Web sampling.** For each split, the steps with the lowest `sha256("m2w"|sample_seed|split|annotation_id|step)`
  are taken. The sample seed defaults to the run seed, so every model is scored on the same steps for a given seed.
  Steps whose gold element does not survive conversion and pruning stay in the sample and count as misses; the JSON
  also reports `target_visible_rate` and the metrics on the visible subset. Task-level success is not reported,
  because only sampled steps are scored.
- **Mind2Web test data is never copied or published.** The harness reads it in place and keeps converted pages in
  memory only. The step log holds only ids, op types, bids and scores (no pages, goals, typed values or reasoning).
  The only thing cached is `eval/.cache/m2w_index.json` (annotation ids and step counts). Never train on it.
- **Seeds** set the MiniWoB task seeds, the Mind2Web sample, the sites subset (only when `--sites-tasks` > 0) and
  the per-request sampling seed (`seed` = hash(run seed, episode, step, attempt)). Sampling uses temperature 1.0
  and top_p 1.0 (the gpt-oss recommendation), with reasoning effort `low`.

## Known limitations (read before comparing to AgentLab)

- **Unnamed icons have no id in the canonical MiniWoB page.** `canon.normalize_axtree` hides unnamed images,
  icons and layout nodes, and their bids go with them. The training data was normalized the same way, so eval
  matches training, but some MiniWoB targets then have no id. Affected tasks: the email-inbox family (10 tasks:
  star, reply and forward icons), the social-media family (3), navigate-tree and drag-items(-grid).
  A few tasks expose no bid even in raw BrowserGym text (click-link, click-color, tic-tac-toe, daily-calendar,
  hot-cold), because their targets are generic spans. AgentLab reaches those through coordinate actions, which
  WebHands does not have. So our MiniWoB number is a bid-only score; it is not directly comparable to the 64.0.
  `--mw-obs raw` skips the normalization, for diagnosis only (it does not match the training format).
- `normalize_axtree` turns hyphenated roles such as `graphics-symbol ''` into `graphics '', -symbol ''`
  (cosmetic; SVG tasks only).
- `browsergym-core` 0.14 pins `playwright==1.44`. That version's first download host (azureedge) is retired, and
  `playwright install chromium` falls back to the akamai mirror on its own, which can be slow. BrowserGym also
  opens a second Chromium per episode for its chat window, so plan on about 300 MB of RAM per MiniWoB worker.

## Requirements

Linux, Python ≥ 3.10, a running vLLM server, and headless Chromium.

```bash
pip install -r eval/requirements.txt      # openai, ijson, browsergym-miniwob (-> browsergym-core, playwright, gymnasium)
playwright install chromium                # add --with-deps (root) if Chromium's system libraries are missing
```

`run.sh` runs `playwright install chromium` on its own; set `WEBHANDS_SKIP_PLAYWRIGHT_INSTALL=1` to skip that.
`WEBHANDS_PW_CHANNEL=chrome` (or `msedge`) makes the task page use an installed browser instead. BrowserGym's chat
window still needs Playwright's own Chromium.

**MiniWoB++ html.** Set `MINIWOB_URL` to a local copy of the html, for example
`export MINIWOB_URL=file:///opt/miniwob-plusplus/miniwob/html/miniwob/`, using the commit pinned by BrowserGym:
`git clone https://github.com/Farama-Foundation/miniwob-plusplus && git -C miniwob-plusplus reset --hard 7fd85d71a4b60325c6585396ec4f48377d049838`.
If `MINIWOB_URL` is unset, the harness downloads that commit once (about 60 MB, html only) into
`eval/.cache/miniwob-plusplus-<sha>/` and uses a `file://` URL.

**Mind2Web test data.** Download `test.zip` from the Hugging Face dataset `osunlp/Mind2Web`. It is
password-protected; the password is on the dataset card. Extract it so the folder holds
`test_task/`, `test_website/` and `test_domain/`, then pass that folder with `--m2w-dir` or `MIND2WEB_TEST_DIR`
(default: `data/public/raw/mind2web/test`). Do not commit it. If the folder is missing, the benchmark is skipped
and the reason is recorded in the results.

**The repo itself.** `eval/` imports `webhands` (the prompt format, the converter and the practice sites) from the
repository root. Nothing else needs installing.

## Serving the model with vLLM

```bash
# base model
vllm serve openai/gpt-oss-20b --served-model-name gpt-oss-20b \
  --tool-call-parser openai --enable-auto-tool-choice --max-model-len 32768 --port 8000
# trained model (same flags; the checkpoint keeps the gpt-oss chat template)
vllm serve /path/to/webhands-checkpoint --served-model-name webhands \
  --tool-call-parser openai --enable-auto-tool-choice --max-model-len 32768 --port 8000

bash eval/run.sh --model gpt-oss-20b --seed 0     # then --seed 1, --seed 2; same for --model webhands
```

The tool parser flags are required, because the harness reads `message.tool_calls`. Reasoning is read from
`message.reasoning` or `message.reasoning_content`. `reasoning_effort` is sent as a top-level request field.

## Options (run.py)

| option | default | meaning |
|---|---|---|
| `--base-url` | `http://localhost:8000/v1` | OpenAI-compatible endpoint; `openrouter` for local testing |
| `--api-key-env` | `OPENAI_API_KEY` | env var holding the key (`EMPTY` if unset; vLLM ignores it) |
| `--reasoning-effort` | `low` | gpt-oss reasoning effort |
| `--temperature` / `--top-p` / `--max-tokens` | 1.0 / 1.0 / 2048 | sampling |
| `--time-budget-min` | 38 | wall-clock budget for this run (sites 20%, Mind2Web 35% of what is left, MiniWoB the rest) |
| `--benchmarks` | `sites,mind2web,miniwob` | subset to run |
| `--concurrency` | 32 | parallel requests for sites and Mind2Web |
| `--sites-tasks` | 0 (all 73) | stratified, seeded subset of the sites tasks |
| `--m2w-steps` / `--m2w-sample-seed` / `--m2w-dir` | 300 / run seed / repo default | Mind2Web sample |
| `--mw-tasks` (`--tasks`) / `--mw-episodes` (`--episodes-per-task`) / `--mw-workers` | 0 (all 125) / 3 / 16 | MiniWoB size and parallel browsers |

Each benchmark can also run alone: `python eval/sites.py`, `python eval/mind2web_offline.py` and
`python eval/miniwob.py` take the same model options.

Small local check (base gpt-oss-20b on OpenRouter; the key is read from `~/.halo.env`):

```bash
bash eval/run.sh --model openai/gpt-oss-20b --base-url openrouter --seed 0 \
  --sites-tasks 12 --m2w-steps 50 --mw-tasks 20 --mw-episodes 1 --mw-workers 6
```
