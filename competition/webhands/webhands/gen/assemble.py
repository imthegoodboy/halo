"""Assemble the Phase 1 (capability) SFT dataset from all built row files.

  - trajectory filter: drop every row of a trajectory whose judged steps were rejected more than 40% of the time
  - balance: no site above SITE_CAP of agent rows; per-source caps; click share watched
  - length: drop rows longer than MAX_TOKENS (Halo drops them anyway; we do it visibly)
  - dedupe: identical (user message, action) rows
  - split: train / val by trajectory (val ~3%), never by row
  - retention rows (general skills) added at RETENTION_SHARE of the final set
Writes data/phase1/final/{train,val}.jsonl, stats.json and NOTICE.md.

Usage: python -m webhands.gen.assemble --web data/phase1/web/*_rows.jsonl --retention data/phase1/retention.jsonl
"""

from __future__ import annotations

import argparse
import collections
import glob
import hashlib
import json
import pathlib
import random
import re

ROOT = pathlib.Path(__file__).resolve().parents[2]
OUT = ROOT / "data" / "phase1" / "final"
SITE_CAP = 0.025
MAX_REJECT = 0.40
# General-skill rows: their answers are ~8x longer than an agent step, so at 15% of rows they carried ~58% of the
# trained tokens. 8% of rows, a balanced mix and answers under ~600 tokens keep the web-agent signal dominant.
RETENTION_SHARE = 0.08
RETENTION_MIX = {"retention/tool_calls": 0.24, "retention/tools": 0.18, "retention/structured": 0.16,
                 "retention/if_personas": 0.18, "retention/if_chat": 0.12, "retention/math": 0.12}
RETENTION_MAX_CHARS = 2400          # thinking + answer, about 600 tokens ...
RETENTION_LONG_SHARE = 0.15         # ... except 15% of each subset, which may be long answers
RETENTION_LONG_MAX_CHARS = 6000     # (up to about 1,500 tokens)
VAL_SHARE = 0.03
SOURCE_CAP = {"webagentlab/webchain": 14000, "osunlp/Mind2Web": 8000, "apurvaga/go-browse-wa": 3000,
              "webhands-env": 2500}
ATTRIBUTION = {
    "webagentlab/webchain": "WebChain v2 (webagentlab/webchain), CC BY 4.0 - human web trajectories; page trees converted to text, reasoning regenerated",
    "osunlp/Mind2Web": "Mind2Web (osunlp/Mind2Web) train split, CC BY 4.0 - human demonstrations; HTML converted to text, reasoning regenerated",
    "apurvaga/go-browse-wa": "Go-Browse (apurvaga/go-browse-wa-raw; code and data MIT, github.com/ApGa/Go-Browse) - only the Qwen2.5-7B-Instruct (Apache-2.0) successful runs; the original task goals (written by Claude/GPT models) were discarded and replaced by goals written from the recorded actions; reasoning regenerated. The sites are WebArena apps (Apache-2.0); map pages show OpenStreetMap data, (c) OpenStreetMap contributors, ODbL",
    "webhands-env": "WebHands practice sites (this project), Apache-2.0",
    "allenai/tulu-3-sft-personas-instruction-following": "Tulu 3 Personas IF (allenai), ODC-BY - prompts only; answers by gpt-oss-20b",
    "nvidia/Nemotron-Instruction-Following-Chat-v1:chat_if": "Nemotron Instruction-Following Chat v1, chat_if (NVIDIA), ODC-BY 1.0 - prompts only; answers by gpt-oss-20b",
    "nvidia/Nemotron-Instruction-Following-Chat-v1:structured_outputs": "Nemotron Instruction-Following Chat v1, structured_outputs (NVIDIA), CC BY 4.0 - prompts only; answers by gpt-oss-20b",
    "nvidia/When2Call:train_sft": "When2Call train_sft (NVIDIA), CC BY 4.0 - prompts and tools only; answers by gpt-oss-20b",
    "openai/gsm8k:main": "GSM8K train (OpenAI), MIT, Copyright (c) 2021 OpenAI - questions only; answers by gpt-oss-20b, kept only if correct",
    "glaiveai/glaive-function-calling-v2": "Glaive Function Calling v2 (glaiveai), Apache-2.0 - prompts and tool schemas only; tool calls by gpt-oss-20b, kept only if they match the reference function",
}


DOMAIN_CAP = 0.30
DOMAIN_ALIASES = {"travel": "travel", "maps/travel": "maps", "shopping": "shopping", "entertainment": "entertainment",
                  "developer": "developer tools", "social/forum": "social / forum", "social_community": "social / forum", "admin/cms": "admin / cms",
                  "jobs_careers": "jobs / careers", "real_estate": "real estate", "food_local": "food / local",
                  "banking": "banking", "email": "email"}


def norm_domain(d: str, source: str = "") -> str:
    k = (d or "").strip().lower()
    return DOMAIN_ALIASES.get(k, k or "other")


SPECIAL = re.compile(r"<\|(start|end|message|channel|call|return|constrain|endoftext|startoftext|endofprompt)\|>")   # gpt-oss special tokens
_TOK = None


def exact_tokens(row: dict) -> int:
    """Token count of the row as the gpt-oss chat template renders it."""
    global _TOK
    if _TOK is None:
        from transformers import AutoTokenizer
        _TOK = AutoTokenizer.from_pretrained("openai/gpt-oss-20b")
    msgs = json.loads(row["messages"])
    for m in msgs:
        for tc in m.get("tool_calls") or []:
            tc["function"]["arguments"] = json.loads(tc["function"]["arguments"])
    tools = json.loads(row["tools"]) if row.get("tools") else None
    text = _TOK.apply_chat_template(msgs, tools=tools or None, tokenize=False,
                                    reasoning_effort=row.get("reasoning_effort") or "low")
    return len(_TOK(text, add_special_tokens=False)["input_ids"])


THOUGHTLESS_SHARE = 0.25          # Mind2Web eval histories carry no thoughts: train on that form too
THOUGHTLESS_SOURCES = {"osunlp/Mind2Web", "webagentlab/webchain"}
_HIST_STEP = re.compile(r"^Step (\d+): (.+?)\n((?:Action|Event): .*)$", re.S)


def strip_history_thoughts(r: dict) -> dict:
    """Same row with every history step written as its bare action (the trained answer is unchanged)."""
    m = json.loads(r["messages"])
    head, page = m[1]["content"].split("\n\nPAGE:\n", 1)
    goal, hist = head.split("\n\nHISTORY:\n", 1)
    if hist.strip() == "No steps yet.":
        return r
    out = []
    for s in re.split(r"(?m)^(?=Step \d+:)", hist):
        s = s.strip()
        if s:
            mm = _HIST_STEP.match(s)
            out.append(f"Step {mm.group(1)}: {mm.group(3)}" if mm else s)
    m[1]["content"] = f"{goal}\n\nHISTORY:\n" + "\n".join(out) + f"\n\nPAGE:\n{page}"
    return {**r, "messages": json.dumps(m, ensure_ascii=False), "history_thoughts": "stripped"}


# --- final cleanup after the judge filters (second independent review, Dec 5) ---------------------------------
VISUAL = [
    (re.compile(r"\bI can see\b"), "I notice"), (re.compile(r"\bI see\b"), "I notice"),   # keeps "I" as subject
    (re.compile(r"\bcan see\b"), "notice"),
    (re.compile(r"\b(is|are|remains?|stays?)\s+((?:now|still|already|clearly)\s+)?visible\b"), r"\1 \2listed"),
    (re.compile(r"\b(?:clearly |now )?visible\s+(?=[a-z\['\"]|$)"), ""),
    (re.compile(r"\bappears to\b"), "seems to"), (re.compile(r"\bappear to\b"), "seem to"),
    (re.compile(r"\bappears\b"), "is present"), (re.compile(r"\bappear\b"), "are present"),
    (re.compile(r"\b(is|are) shown\b"), r"\1 listed"), (re.compile(r"\bshown\b"), "listed"),
    (re.compile(r"\b(is|are) displayed\b"), r"\1 listed"), (re.compile(r"\bdisplays\b"), "lists"),
    (re.compile(r"\bdisplayed\b"), "listed"), (re.compile(r"\bdisplaying\b"), "listing"),
]
# quoted element names; an apostrophe inside a word (I'm, I'll, Kohl's) does not open or close a quote
_QUOTED = re.compile(r"((?<!\w)'(?:[^'\\]|\\.)*?'(?!\w)|\"[^\"]*\"|“[^”]*”)")
CJK = re.compile(r"[぀-ヿ㐀-鿿가-힯]")
CLAIMS_ON = re.compile(r"\b(selected|checked|ticked|applied|enabled)\b", re.I)


def unvisual(text: str) -> str:
    """Text-only wording for reasoning: 'I can see X' -> 'I notice X', 'is visible' -> 'is listed'.
    Quoted element names are never touched."""
    parts = _QUOTED.split(text)
    for i in range(0, len(parts), 2):
        s = parts[i]
        for pat, rep in VISUAL:
            s = pat.sub(rep, s)
        parts[i] = s
    return "".join(parts)


def final_cleanup(rows: list[dict], manual: list[dict], stats: dict) -> list[dict]:
    from webhands.pageclean import LINE, clean_page
    man_ids = {(d["traj_id"], d["step"]) for d in manual if d.get("traj_id") != "retention"}
    out = []
    for r in rows:
        if (r.get("traj_id"), str(r.get("step"))) in man_ids:
            stats["dropped_manual_review"] = stats.get("dropped_manual_review", 0) + 1
            continue
        m = json.loads(r["messages"])
        fn = m[2]["tool_calls"][0]["function"]
        args = json.loads(fn["arguments"])
        head, page_block = m[1]["content"].split("\n\nPAGE:\n", 1)
        url_line, _, page = page_block.partition("\n")
        if r.get("source") == "webagentlab/webchain" and fn["name"] == "select_option":
            stats["dropped_webchain_select"] = stats.get("dropped_webchain_select", 0) + 1
            continue                                # its <select> options were never captured
        if r.get("source") != "webhands-env" and sum(1 for ln in page.split("\n") if CJK.search(ln)) >= 5:
            stats["dropped_cjk_page"] = stats.get("dropped_cjk_page", 0) + 1
            continue
        prev = re.findall(r"Action: click\('([^']+)'\)", head)
        if prev and CLAIMS_ON.search(m[2].get("content") or ""):
            line = next((ln for ln in page.split("\n") if re.match(rf"^\t*\[{re.escape(prev[-1])}\] ", ln)), "")
            lm = LINE.match(line)
            if lm and lm.group(3) in ("checkbox", "radio") and "checked='false'" in line:
                stats["dropped_stale_checkbox"] = stats.get("dropped_stale_checkbox", 0) + 1
                continue
        page2, _ = clean_page(page, args.get("bid"))
        goal, hist = head.split("\n\nHISTORY:\n", 1)
        hist2 = "\n".join(unvisual(ln) if ln.startswith("Step ") else ln for ln in hist.split("\n"))
        m[1]["content"] = f"{goal}\n\nHISTORY:\n{hist2}\n\nPAGE:\n{url_line}\n{page2}"
        m[2]["content"] = unvisual(m[2].get("content") or "")
        r = {**r, "messages": json.dumps(m, ensure_ascii=False)}
        out.append(r)
    return out


# Every row carries every column, as a string: the Hub's JSON loader infers the schema per file block, and a
# column present on only some rows (resampled, template, ...) made blocks disagree ("column names don't match").
OUTPUT_COLUMNS = ["messages", "tools", "reasoning_effort", "source", "license", "subset", "traj_id", "step", "site",
                  "domain", "action", "rationale_mode", "rationale_model", "judge_model", "judged", "generator",
                  "generator_version", "template", "step_kind", "history_thoughts", "resampled", "obs_tokens_est"]


def dense_row(r: dict) -> dict:
    extra = set(r) - set(OUTPUT_COLUMNS)
    if extra:
        raise ValueError(f"unexpected output columns {sorted(extra)}: add them to OUTPUT_COLUMNS")
    out = {}
    for k in OUTPUT_COLUMNS:
        v = r.get(k)
        out[k] = "" if v is None else (str(v).lower() if isinstance(v, bool) else str(v))
    return out


def n_tokens_est(row: dict) -> int:
    return (len(row["messages"]) + len(row.get("tools", ""))) // 3     # conservative chars/3


def load_rows(paths: list[str]) -> list[dict]:
    rows = []
    for pat in paths:
        for p in glob.glob(pat):
            rows += [json.loads(l) for l in open(p, encoding="utf-8") if l.strip()]
    return rows


def reject_ratio_by_traj(episode_paths: list[str]) -> dict:
    ratio = {}
    for pat in episode_paths:
        for p in glob.glob(pat):
            for line in open(p, encoding="utf-8"):
                e = json.loads(line)
                judged = [l for l in e.get("log", []) if l.get("status") in ("ok", "judge_rejected", "rejected_text")]
                if judged:
                    bad = sum(1 for l in judged if l["status"] != "ok")
                    ratio[e.get("traj_id") or e.get("task_id")] = bad / len(judged)
    return ratio


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--web", nargs="+", default=[str(ROOT / "data/phase1/web/*_rows.jsonl")])
    ap.add_argument("--retention", nargs="+", default=[str(ROOT / "data/phase1/retention.jsonl")])
    ap.add_argument("--max-tokens", type=int, default=8192)
    ap.add_argument("--verdicts", default=str(ROOT / "data/phase1/judge_extra"),
                    help="folder with final.jsonl / retention.jsonl from scripts/judge_extra.py (rejected rows dropped)")
    args = ap.parse_args()
    rng = random.Random("webhands-assemble-v1")
    web = [r for r in load_rows(args.web) if "_dry" not in r.get("rationale_model", "") and r.get("rationale_model") != "dry"]
    rejected, action_rejected = set(), set()
    mr_path = pathlib.Path(args.verdicts) / "manual_reject.jsonl"   # rows the independent reviewers marked bad
    manual = [json.loads(l) for l in open(mr_path, encoding="utf-8")] if mr_path.exists() else []
    rejected |= {d["key"] for d in manual if d.get("traj_id") == "retention"}
    for vf in ("final.jsonl", "retention.jsonl"):
        vp = pathlib.Path(args.verdicts) / vf
        if vp.exists():
            rejected |= {json.loads(l)["key"] for l in open(vp, encoding="utf-8") if json.loads(l).get("ok") is False}
    action_passed: set | None = None          # scripts/judge_actions.py: keep only rows the judge PASSED
    for ap_path in sorted(pathlib.Path(args.verdicts).glob("actions*.jsonl")):
        action_passed = action_passed or set()
        for l in open(ap_path, encoding="utf-8"):
            d = json.loads(l)
            (action_passed.add if d.get("ok") is True else action_rejected.add)(d["key"])

    def rkey(r: dict) -> str:
        return hashlib.sha256(r["messages"].encode()).hexdigest()
    eps = [p.replace("_rows.jsonl", "_episodes.jsonl") for p in args.web]
    ratio = reject_ratio_by_traj(eps)
    stats: dict = {"loaded_web_rows": len(web)}

    before = len(web)
    web = [r for r in web if rkey(r) not in rejected]
    stats["dropped_final_msg_judge"] = before - len(web)
    before = len(web)
    web = [r for r in web if rkey(r) not in action_rejected and (action_passed is None or rkey(r) in action_passed)]
    stats["dropped_action_judge"] = before - len(web)
    web = final_cleanup(web, manual, stats)
    # 0. decontaminate: drop trajectories whose goal matches / overlaps a benchmark test task
    import importlib.util
    spec = importlib.util.spec_from_file_location("contam", ROOT / "scripts" / "contamination.py")
    contam = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(contam)
    bench = contam.mind2web_test_tasks() + contam.miniwob_tasks()
    bench_norm = {contam.norm(t) for t in bench}
    bench_grams = set().union(*(contam.grams(t) for t in bench)) if bench else set()

    def goal_of(r: dict) -> str:
        u = json.loads(r["messages"])[1]["content"]
        return u.split("\n", 1)[0][6:] if u.startswith("GOAL: ") else ""
    bad_traj = {r["traj_id"] for r in web
                if contam.norm(goal_of(r)) in bench_norm or contam.grams(goal_of(r)) & bench_grams}
    before = len(web)
    web = [r for r in web if r["traj_id"] not in bad_traj]
    stats["dropped_contaminated_rows"] = before - len(web)
    stats["dropped_contaminated_trajectories"] = len(bad_traj)
    stats["benchmark_tasks_checked"] = len(bench)
    # 1. trajectory filter
    keep = [r for r in web if ratio.get(r["traj_id"], 0.0) <= MAX_REJECT]
    stats["dropped_messy_traj_rows"] = len(web) - len(keep)
    # 2. length (exact gpt-oss token count for rows near the limit)
    before = len(keep)
    keep = [r for r in keep if not SPECIAL.search(r["messages"])]
    stats["dropped_special_tokens"] = before - len(keep)
    before = len(keep)
    keep = [r for r in keep if n_tokens_est(r) <= args.max_tokens * 0.8 or exact_tokens(r) <= args.max_tokens]
    stats["dropped_too_long"] = before - len(keep)
    # 3. dedupe
    seen, ded = set(), []
    for r in keep:
        m = json.loads(r["messages"])
        h = hashlib.sha256((m[1]["content"] + json.dumps(m[2]["tool_calls"][0]["function"])).encode()).hexdigest()
        if h not in seen:
            seen.add(h)
            ded.append(r)
    stats["dropped_duplicates"] = len(keep) - len(ded)
    keep = ded
    # 4. per-source caps (whole trajectories, shuffled)
    by_src = collections.defaultdict(lambda: collections.defaultdict(list))
    for r in keep:
        by_src[r["source"]][r["traj_id"]].append(r)
    capped = []
    for src, trajs in by_src.items():
        ids = sorted(trajs)
        rng.shuffle(ids)
        n = 0
        for t in ids:
            if n >= SOURCE_CAP.get(src, 10 ** 9):
                break
            capped += trajs[t]
            n += len(trajs[t])
    keep = capped
    # 5. site cap (drop whole trajectories from the biggest sites until under cap)
    total = len(keep)
    by_site = collections.defaultdict(lambda: collections.defaultdict(list))
    for r in keep:
        by_site[r.get("site") or r["source"]][r["traj_id"]].append(r)
    final_web = []
    limit = max(50, int(SITE_CAP * total))
    for site, trajs in by_site.items():
        if site == "webhands-env" or str(site).startswith(("paywise", "quickmail")):
            limit_s = 10 ** 9
        else:
            limit_s = limit
        ids = sorted(trajs)
        rng.shuffle(ids)
        n = 0
        for t in ids:
            if n + len(trajs[t]) > limit_s and n > 0:
                continue
            final_web += trajs[t]
            n += len(trajs[t])
    stats["dropped_site_cap"] = total - len(final_web)
    # 5b. domain cap: one label per domain, then no domain above DOMAIN_CAP (whole trajectories dropped)
    for r in final_web:
        r["domain"] = norm_domain(r.get("domain", ""), r.get("source", ""))
    before = len(final_web)
    by_dom = collections.defaultdict(lambda: collections.defaultdict(list))
    for r in final_web:
        by_dom[r["domain"]][r["traj_id"]].append(r)
    for _ in range(5):                                   # iterate: removing rows changes every share
        total = sum(len(t) for d in by_dom.values() for t in d.values())
        over = [d for d, trajs in by_dom.items() if sum(map(len, trajs.values())) > DOMAIN_CAP * total]
        if not over:
            break
        for d in over:
            rows_d = sum(map(len, by_dom[d].values()))
            other = total - rows_d
            target = int(DOMAIN_CAP * other / (1 - DOMAIN_CAP))
            ids = sorted(by_dom[d])
            rng.shuffle(ids)
            kept, n = {}, 0
            for t in ids:
                if n + len(by_dom[d][t]) <= target:
                    kept[t] = by_dom[d][t]
                    n += len(by_dom[d][t])
            by_dom[d] = kept
    final_web = [r for d in by_dom.values() for t in d.values() for r in t]
    stats["dropped_domain_cap"] = before - len(final_web)
    # 6. split by trajectory
    trajs = sorted({r["traj_id"] for r in final_web})
    rng.shuffle(trajs)
    val_ids = set(trajs[:max(1, int(len(trajs) * VAL_SHARE))])
    train = [r for r in final_web if r["traj_id"] not in val_ids]
    val = [r for r in final_web if r["traj_id"] in val_ids]
    # 7. retention
    ret = load_rows(args.retention) if args.retention else []
    n_judge = len(ret)
    ret = [r for r in ret if rkey(r) not in rejected]
    stats["dropped_retention_judge"] = n_judge - len(ret)
    n0 = len(ret)
    ret = [r for r in ret if not SPECIAL.search(r["messages"])
           and (n_tokens_est(r) <= args.max_tokens * 0.8 or exact_tokens(r) <= args.max_tokens)]
    stats["dropped_retention_bad"] = n0 - len(ret)
    n0 = len(ret)

    def ret_chars(r: dict) -> int:
        a = json.loads(r["messages"])[-1]
        return len(a.get("content") or "") + len(a.get("thinking") or "") + \
            sum(len(t["function"]["arguments"]) for t in a.get("tool_calls") or [])
    ret = [r for r in ret if ret_chars(r) <= RETENTION_LONG_MAX_CHARS]
    stats["dropped_retention_long"] = n0 - len(ret)
    n_ret = int(len(train) * RETENTION_SHARE / (1 - RETENTION_SHARE))
    by_sub: dict = collections.defaultdict(lambda: ([], []))
    for r in ret:
        by_sub[r.get("subset", "")][0 if ret_chars(r) <= RETENTION_MAX_CHARS else 1].append(r)
    ret_train, ret_val = [], []
    for sub, share in RETENTION_MIX.items():
        short, long_ = by_sub[sub]
        rng.shuffle(short)
        rng.shuffle(long_)
        n_sub = round(n_ret * share)
        n_long = min(len(long_), round(n_sub * RETENTION_LONG_SHARE))   # keep some long answers: no "always short"
        k_val = max(1, round(len(short) * 0.03)) if short else 0
        ret_val += short[:k_val]
        ret_train += long_[:n_long] + short[k_val:k_val + n_sub - n_long]
    stats["retention_long_rows"] = sum(ret_chars(r) > RETENTION_MAX_CHARS for r in ret_train)
    stats["retention_mix"] = dict(collections.Counter(r.get("subset") for r in ret_train))
    for r in ret_train + ret_val:
        r.setdefault("traj_id", "retention")
    train += ret_train
    val += ret_val
    def thoughtless(r: dict) -> bool:
        h = hashlib.sha256(f"{r.get('traj_id')}:{r.get('step')}".encode()).digest()[0]
        return r.get("source") in THOUGHTLESS_SOURCES and h < 256 * THOUGHTLESS_SHARE
    train = [strip_history_thoughts(r) if thoughtless(r) else r for r in train]
    val = [strip_history_thoughts(r) if thoughtless(r) else r for r in val]
    stats["history_thoughts_stripped"] = sum(r.get("history_thoughts") == "stripped" for r in train)
    rng.shuffle(train)
    OUT.mkdir(parents=True, exist_ok=True)
    for name, rows in (("train", train), ("val", val)):
        with (OUT / f"{name}.jsonl").open("w", encoding="utf-8") as f:
            for r in rows:
                f.write(json.dumps(dense_row(r), ensure_ascii=False) + "\n")
    # stats
    def dist(rows, key, top=15):
        c = collections.Counter(str(r.get(key, "")) for r in rows)
        return {k: round(v / max(1, len(rows)), 4) for k, v in c.most_common(top)}
    agent_train = [r for r in train if r.get("source") in SOURCE_CAP or r.get("source") == "webhands-env"]
    stats.update({"train_rows": len(train), "val_rows": len(val), "agent_train_rows": len(agent_train),
                  "retention_train_rows": len(ret_train), "trajectories": len(trajs), "val_trajectories": len(val_ids),
                  "sites": len({r.get('site') for r in agent_train}), "by_source": dist(agent_train, "source"),
                  "by_action": dist(agent_train, "action"), "top_sites": dist(agent_train, "site"),
                  "by_domain": dist(agent_train, "domain"), "rationale_mode": dist(agent_train, "rationale_mode")})
    (OUT / "stats.json").write_text(json.dumps(stats, indent=1), encoding="utf-8")
    notice = ["# NOTICE - sources, licences and models", "",
              "Our own additions (conversion code output, practice-site data, regenerated reasoning, new goals) are "
              "released under Apache-2.0. Third-party portions stay under their original licences (CC BY 4.0, ODC-BY "
              "1.0, MIT, Apache-2.0, ODbL), all permissive with attribution:", ""]
    for src in sorted({r.get("source", "") for r in train + val}):
        notice.append(f"- {ATTRIBUTION.get(src, src)}")
    notice += ["", "Licence texts: CC BY 4.0 https://creativecommons.org/licenses/by/4.0/ ; ODC-BY 1.0 "
               "https://opendatacommons.org/licenses/by/1-0/ ; MIT https://opensource.org/license/mit ; Apache-2.0 "
               "https://www.apache.org/licenses/LICENSE-2.0 ; ODbL https://opendatacommons.org/licenses/odbl/", "",
               "## Models that generated text in this dataset", "",
               "- DeepSeek V4.1-Flash-1017 and V4.1-Flash-1017-Fast (MIT weights; DeepSeek Open Platform ToS 4.2 allows "
               "training on outputs), served on Baseten: all step-by-step reasoning in agent rows and the new "
               "Go-Browse goals.",
               "- DeepSeek V4.1-Flash-1017 via OpenRouter: the system prompt and tool descriptions, and the "
               "practice-site content (people, e-mails, bills, task goals).",
               "- gpt-oss-20b (Apache-2.0), via OpenRouter: all general-skill answers (self-distillation).",
               "- Judges used only as filters (none of their text is in the data): GLM-5.2, GLM-5.2-Fast, GLM-5.3, "
               "GLM-5.3-Flash, GLM-5.4 (Z.ai, served on Baseten).",
               "- Go-Browse final messages and actions were produced by Qwen2.5-7B-Instruct (Apache-2.0).",
               "", "Every agent row passed an action-level judge (progress, faithfulness to the goal, reasoning matches "
               "the action); guided reasoning also passed the build-time step judge, and final messages passed a "
               "strict support/honesty judge. General-skill rows passed a strict correctness judge (math rows were "
               "checked against the GSM8K answer instead).",
               "", "Model-generated text is AI-generated (DeepSeek ToS 8.1 disclosure). Pages contain third-party "
               "website text as captured by the source datasets."]
    (OUT / "NOTICE.md").write_text("\n".join(notice), encoding="utf-8")
    print(json.dumps(stats, indent=1))


if __name__ == "__main__":
    main()
