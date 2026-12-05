"""Write the Hugging Face dataset card (README.md) for data/phase1/final from stats.json and NOTICE.md.

Usage: python scripts/make_dataset_card.py [--repo USER/webhands-phase1] [--writeup URL]
"""

from __future__ import annotations

import argparse
import json
import pathlib

ROOT = pathlib.Path(__file__).resolve().parents[1]
FINAL = ROOT / "data" / "phase1" / "final"

# exact upstream revisions used (local download metadata / HF cache snapshots, 2026-12-04/05)
SOURCES = [
    ("WebChain v2", "webagentlab/webchain", "59ab57fea3d6270c260b6603418afb93dee8c1ce", "CC BY 4.0",
     "human trajectories on live websites; saved page trees converted to accessibility-tree text"),
    ("Mind2Web (train split only)", "osunlp/Mind2Web", "17ece8eb89862368edc0cc806acee6fca5163474", "CC BY 4.0",
     "human demonstrations; HTML converted to accessibility-tree text"),
    ("Go-Browse (raw runs)", "apurvaga/go-browse-wa-raw", "1b7905646bbc886051152d009475dc70b851fd5c", "MIT",
     "Qwen2.5-7B-Instruct successful runs on WebArena apps only; original model-written goals discarded and "
     "rewritten from the recorded actions"),
    ("Tulu 3 Personas IF", "allenai/tulu-3-sft-personas-instruction-following",
     "fe0c7d350c9b4542b8d829a6f1daa1c259f0ba0e", "ODC-BY 1.0", "prompts only"),
    ("Nemotron Instruction-Following Chat v1 (chat_if, structured_outputs)",
     "nvidia/Nemotron-Instruction-Following-Chat-v1", "83dcd3aded0d289b0bbc018d3f9af4c5dd4005df",
     "ODC-BY 1.0 (chat) / CC BY 4.0 (structured)", "prompts only"),
    ("When2Call (train_sft)", "nvidia/When2Call", "0582f7749df63a96fdc3070932e83e72396ace53", "CC BY 4.0",
     "prompts and tool schemas only"),
    ("GSM8K (train)", "openai/gsm8k", "740312add88f781978c0658806c59bc2815b9866", "MIT", "questions only"),
    ("Glaive Function Calling v2", "glaiveai/glaive-function-calling-v2", "e7f4b6456019f5d8bcb991ef0dd67d8ff23221ac",
     "Apache-2.0", "single-turn prompts and tool schemas only"),
]


def pct(d: dict, k: str) -> str:
    return f"{100 * d.get(k, 0):.1f}%"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", default="nikkuisgoodboy/webhands-phase1")
    ap.add_argument("--writeup", default="(link added at submission)")
    args = ap.parse_args()
    s = json.loads((FINAL / "stats.json").read_text(encoding="utf-8"))
    notice = (FINAL / "NOTICE.md").read_text(encoding="utf-8")
    src_rows = "\n".join(f"| {n} | [`{r}`](https://huggingface.co/datasets/{r}/tree/{rev}) `{rev[:10]}` | {lic} | {use} |"
                         for n, r, rev, lic, use in SOURCES)
    act = s.get("by_action", {})
    dom = ", ".join(f"{k} {100 * v:.0f}%" for k, v in list(s.get("by_domain", {}).items())[:10])
    mix = ", ".join(f"{k.split('/')[-1]} {v}" for k, v in (s.get("retention_mix") or {}).items())
    card = f"""---
license: other
license_name: apache-2.0-plus-source-licences
license_link: https://huggingface.co/datasets/{args.repo}/blob/main/NOTICE.md
language:
- en
task_categories:
- text-generation
tags:
- web-agent
- browser-agent
- computer-use
- tool-calling
- accessibility-tree
- browsergym
- sft
- gpt-oss
- halo
size_categories:
- 10K<n<100K
configs:
- config_name: default
  data_files:
  - split: train
    path: train.jsonl
  - split: validation
    path: val.jsonl
---

# WebHands Phase 1: text-only web agent SFT data

Supervised fine-tuning data that teaches **gpt-oss-20b** to operate any website from text alone: at every step
the model reads the task (GOAL), its earlier steps (HISTORY) and the page as an accessibility tree (PAGE), writes
one short reason, and calls one BrowserGym action (`click`, `fill`, `select_option`, `hover`, `press`, `scroll`,
`goto`, `go_back`, tab actions, `send_msg_to_user`, `report_infeasible`).

Built for the **White Circle Halo Competition** (post-training track); the model is trained with **Halo**.
Write-up: {args.writeup}

## Size
- **train: {s['train_rows']:,} rows**: {s['agent_train_rows']:,} web-agent steps on **{s['sites']} websites** and
  {s['retention_train_rows']:,} general-skill rows ({mix}).
- **validation: {s['val_rows']:,} rows**, split by trajectory (no trajectory or goal is in both splits).
- Actions: click {pct(act, 'click')}, fill {pct(act, 'fill')}, send_msg_to_user {pct(act, 'send_msg_to_user')},
  select_option {pct(act, 'select_option')}, hover {pct(act, 'hover')}, goto {pct(act, 'goto')}, other rest.
- Domains: {dom}.

## Row format
One JSON object per line. `messages` is a JSON string `[system, user, assistant]` in OpenAI tool-calling form;
`tools` is a JSON string of the 15 tool schemas; `reasoning_effort` is `low` for agent rows. The assistant turn has
`content` = the reasoning (rendered as the harmony analysis channel) and exactly one `tool_calls` entry. General-skill
rows have `content` = answer and `thinking` = reasoning, or a tool call. Every row carries the same metadata
columns as strings, empty where they do not apply: `source`, `license`, `subset`, `traj_id`, `step`, `site`,
`domain`, `action`, `rationale_mode` (free / guided), `rationale_model`, `judge_model`, `judged`, `generator`,
`template` and `step_kind` (practice sites), `history_thoughts`, `resampled`, `obs_tokens_est`.

Use with Halo SFT: `chat_template: jinja-templates/gpt-oss/gpt-oss-harmony.jinja`, `force_chat_template: true`,
`assistant_message_template: "<|start|>assistant"`, `conversation_field: messages`, `tools_field: tools`,
`reasoning_effort_field: reasoning_effort` (verified: the reasoning and the call are trained, the prompt is not).

## Sources (exact revisions)
| Source | Hub revision | Licence | Used as |
|---|---|---|---|
{src_rows}
| WebHands practice sites | this project | Apache-2.0 | a synthetic bank and webmail with a scripted expert (mistakes + recoveries); every episode verified |

## How it was made
1. **Conversion** of every source to one canonical page format (BrowserGym accessibility-tree text), long pages
   trimmed without hiding the target.
2. **Reasoning** for every step written by DeepSeek V4.1-Flash-1017 (MIT): it first tries to pick the action itself
   (kept when it matches), otherwise it explains the known action. Automatic gates reject reasoning with numbers or
   ids not on the page, visual words, markdown or prompt copying.
3. **Judges** from another model family (GLM-5.x) - their text is never training data:
   - a step judge (grounded / justified / sensible) at build time; trajectories with >40% rejected steps dropped;
   - an action judge on every agent row (makes progress, faithful to the goal, reasoning matches the action);
   - a strict judge on every final message (claims supported by the page, honest about effects);
   - a strict correctness judge on general-skill answers (math is checked against the GSM8K answer).
4. **Cleaning** shared with the evaluation code, so training and test prompts look the same: HTML and script junk
   removed, secrets (tokens, session ids) and personal details hidden, BrowserGym conventions for text and states,
   uniform history; bad steps dropped (invented inputs, hidden dropdown values, wasted focus clicks, loops, give-ups
   without a stated reason, reasoning that contradicts its action).
5. **Assembly**: benchmark decontamination (exact and 13-gram goal overlap with Mind2Web test splits and MiniWoB++:
   0 overlaps), duplicates removed, at most 2.5% of rows per site and 30% per domain, at most 8,192 tokens per row
   (gpt-oss tokenizer), general skills at {100 * s['retention_train_rows'] / s['train_rows']:.1f}% of rows (85% of them answers under ~600 tokens, 15% longer).

## General-skill rows
gpt-oss-20b answers prompts from the listed instruction-following, structured-output, tool-calling and math sets
itself (self-distillation), so web training does not erode these skills. Only answers that passed the checks are
kept (valid JSON/YAML/XML against the schema, tool calls with the reference function and no guessed values, correct
math, no made-up facts or sources).

## Limitations
- English only. Real-site pages come from 2023-2025 captures; sites change.
- Human trajectories on real sites (WebChain, Mind2Web) never end with an answer message; stopping and answering is
  learned from the Go-Browse and practice-site rows.
- Mind2Web pages have no URL (`URL: unknown`).
- Pages contain third-party website text as captured by the source datasets.

## Licence and attribution
{notice.split(chr(10), 1)[1] if notice.startswith('#') else notice}
"""
    (FINAL / "README.md").write_text(card, encoding="utf-8")
    print(f"wrote {FINAL / 'README.md'} ({len(card)} chars)")


if __name__ == "__main__":
    main()
