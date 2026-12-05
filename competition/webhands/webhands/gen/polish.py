"""Polish built rows before assembly (no regeneration of the target reasoning).

Page, history and goal cleaning use the SAME functions as eval (webhands/pageclean.py via webfmt.render_user), so
training rows look exactly like what the model sees at test time.

  1. PAGE: webhands.pageclean.clean_page (HTML / secrets / script junk / BrowserGym conventions) plus privacy
     redaction on real-site pages: greeting names, member ids, e-mail addresses that are not in the GOAL or the
     answer.
  2. GOAL: webfmt.clean_goal ("Task N:" prefixes, stray dashes and quotes).
  3. HISTORY: one-line steps without a thought, pageclean.tidy_event for events (uninformative ones dropped and the
     steps renumbered), empty thoughts filled from the teacher's reasoning only when that step fully passed the judge.
  4. Drop rows that would teach something wrong:
     - invented fill values; select_option with an option text that is not visible;
     - a click on a text field filled on the very next step; a hover on an element clicked on the next step;
     - an exact repeat of the previous fill / hover / select;
     - a target that is StaticText (BrowserGym gives text no id) or whose name is CSS / script;
     - reasoning that contradicts the action (says it will type, but clicks; cites other ids but not the target);
     - Go-Browse scrolls (the tree already holds the whole page) and give-ups not based on a stated site state;
     - histories with broken text ids or an earlier final message;
     - trajectories showing an annotator's own account data, or a possibly real booking number.
  5. Carry the strict final-message judge verdicts over to the new rows (keyed by source, trajectory and step).

Usage: python -m webhands.gen.polish  ->  data/phase1/web_polished/<name>_rows.jsonl (+ episodes copied)
"""

from __future__ import annotations

import collections
import hashlib
import json
import pathlib
import re
import shutil

from webhands import webfmt
from webhands.pageclean import LINE, SCRIPT, clean_page, hide_secrets, tidy_event

ROOT = pathlib.Path(__file__).resolve().parents[2]
SRC = ROOT / "data" / "phase1" / "web"
DST = ROOT / "data" / "phase1" / "web_polished"
VERDICTS = ROOT / "data" / "phase1" / "judge_extra" / "final.jsonl"
NAMES = ["webchain_a", "webchain_b", "webchain_c", "mind2web", "gobrowse", "env"]
TEXT_INPUT = {"textbox", "searchbox", "combobox", "textarea", "spinbutton"}
REAL_SITE = {"webagentlab/webchain", "osunlp/Mind2Web", "apurvaga/go-browse-wa"}

# privacy audit (2026-12-05): an annotator's own logged-in account (motel6 / cheapoair / property24), and a
# possibly real booking number typed into iberia's boarding-pass lookup
DROP_TRAJ = {
    "052cbb22dc6290e6926a0e04b88fcbadf5fffd2c43a722efebdafffc66b1b984", "08c162c664b847c42f1f9fa7cb28b4b65983a71585f7dd2f7f2f7ec109ecff59",
    "0ea6e603164bebb449fc02a31571e67724fdc84df723b3ef02d7d117fc6c5036", "30cb195ea05f27080fff0204e4b0ead34c57d4031456cae00f309d53f983f582",
    "31a21ff631f7cd72ee94cb0517e8fc099dbeec49253f1d7b00fe766c18b6797c", "334ec2b81c6eb84673f5fbd2b626fe85d708f742384222ea5022db7bfa3db349",
    "3634026cbe1ff103aa64885c9420dc895319ecb1be806a15badac80d95bb3728", "6790c9f9dba3b1d6880234ef0a59e8102a417c04012908cf38aa1a1233b53f99",
    "7b863a764144e90a85a02e237a14a81f002472fbcf60099bd1e790b8dd50fb25", "a30adea7c5563d8fb5c7ca45aec17dd877391b348ccf0ca2e50244d876e9ac57",
    "a5631d5e3830e0866baf7165210efcbcc786f3a6985154cfc271043a26e00a91", "ab160800af1b6af8b65262251cf14f79bc0695e620748c5a04d827e9889d81bd",
    "bbc12189ac85c5367c24dd30894c0dd545ca6a946c22182a7f7cfcd85bb45354", "d2397eb9423dd73bcf69db1c2e94fe34b15c59d6e2e1392dfbdf608a882245fe",
    "75b2d571636cc717c8b9d3ac776c6a319e381eed2d325575891e7a009c36df08",
}
GREETING = re.compile(r"\b(Welcome|Hi|Hello|Hey)(,?\s+)[一-鿿぀-ヿ가-힯]{1,4}(?=\s*[!,.])")
MEMBER_ID = re.compile(r"((?:Member|Membership|Loyalty|Account|Customer)\s*(?:ID|No\.?|Number|#)\s*:?\s*)[A-Z0-9*]{5,}",
                       re.I)
EMAIL = re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")
SAY_TYPE = re.compile(r"\b(?:I'll|I will|let me|going to|so I can)\s+(?:enter|type|input|fill in)\b", re.I)


def redact_private(page: str, keep: str) -> tuple[str, int]:
    """Real-site pages: hide personal details that are not part of the task (GOAL / answer)."""
    n = 0
    keep_l = keep.lower()

    def mail(m):
        nonlocal n
        if m.group(0).lower() in keep_l:
            return m.group(0)
        n += 1
        return "[hidden]"
    page, k1 = GREETING.subn(r"\1\2Alex", page)
    page, k2 = MEMBER_ID.subn(r"\1[hidden]", page)
    page = EMAIL.sub(mail, page)
    return page, n + k1 + k2


STEP = re.compile(r"^Step (\d+):(.*)$")
TEXT_ID = re.compile(r"^Action: (?:click|hover|fill|select_option|clear|focus|dblclick)\('([^']*)'")


def rerender_history(hist: str, log_by_step: dict) -> tuple[str | None, collections.Counter]:
    """Parse 'Step i: thought / Action: x' blocks, clean them and renumber. None = the history is unusable."""
    stats = collections.Counter()
    if hist.strip() == "No steps yet.":
        return hist, stats
    items, cur = [], None
    for line in hist.split("\n"):
        m = STEP.match(line)
        if m:
            rest = m.group(2).strip()
            cur = {"i": int(m.group(1)), "thought": "", "act": None}
            if rest.startswith("Action: ") or rest.startswith("Event: "):
                cur["act"] = rest
            else:
                cur["thought"] = rest
            items.append(cur)
        elif cur is not None and (line.startswith("Action: ") or line.startswith("Event: ")):
            cur["act"] = line
        elif cur is not None and line.strip():
            cur["thought"] = (cur["thought"] + " " + line.strip()).strip()
    out = []
    for it in items:
        th, act = it["thought"], it["act"] or "Event: (unrecorded action)"
        if act.startswith("Event: "):
            raw = act[7:].strip()
            if raw.startswith(("send_msg_to_user", "report_infeasible")):
                return None, stats                # the episode already "finished" once: not a clean example
            ev = tidy_event(raw)
            if ev is None:
                stats["event_dropped"] += 1
                continue
            stats["event_rewritten"] += ev != raw
            act = "Event: " + ev
        else:
            if act.startswith(("Action: send_msg_to_user", "Action: report_infeasible")):
                return None, stats
            m = TEXT_ID.match(act)
            if m and not re.fullmatch(r"[a-zA-Z]{0,2}\d+", m.group(1)):
                stats["text_id_history"] += 1
                return None, stats
        if not th:
            log = log_by_step.get(it["i"] - 1) or {}
            if log.get("thinking") and log.get("status") == "ok":
                th = log["thinking"]
                stats["thought_filled"] += 1
        out.append((th, act))
    if not out:
        return "No steps yet.", stats
    lines = []
    for n, (th, act) in enumerate(out, 1):
        lines.append(f"Step {n}: {th}\n{act}" if th else f"Step {n}: {act}")
        stats["one_line_step"] += not th
    return "\n".join(lines), stats


KEEP_INFEASIBLE = re.compile(r"out of stock|cart is empty|no items in (your|the) (shopping )?cart|not in (your|the) "
                             r"(shopping )?cart|not logged in|already (set|exists|enabled|disabled|in)|no pipelines|"
                             r"no topics|no diary|not blocking|only one shipping|no other websites|same email address",
                             re.I)


def _act(log_entry: dict | None) -> tuple[str | None, dict]:
    if not log_entry or not log_entry.get("action"):
        return None, {}
    try:
        a = webfmt.parse_action_str(log_entry["action"])
    except Exception:
        return None, {}
    if not isinstance(a, dict):
        return None, {}
    return a.get("name"), {k: (str(v) if k == "bid" else v) for k, v in (a.get("args") or {}).items()}


def _target_line(page: str, bid: str) -> tuple[str, str]:
    for line in page.split("\n"):
        m = LINE.match(line)
        if m and m.group(2) == bid:
            return m.group(3), m.group(4) or ""
    return "", ""


def drop_reason(name: str, args: dict, src: str, step: int, page: str, goal: str, hist: str, thought: str,
                log_by_step: dict) -> str | None:
    blob = (goal + "\n" + hist + "\n" + page).lower()
    bid = str(args.get("bid", "")) if args.get("bid") is not None else ""
    role, tname = _target_line(page, bid) if bid else ("", "")
    nxt_name, nxt_args = _act(log_by_step.get(step + 1))
    prv_name, prv_args = _act(log_by_step.get(step - 1))
    if bid and role == "StaticText":
        return "statictext_target"
    if bid and tname and SCRIPT.search(tname):
        return "css_target"
    cited = set(re.findall(r"\[(\d+)\]", thought))
    if bid and cited and bid not in cited:
        return "reasoning_cites_other_id"
    if name == "click" and SAY_TYPE.search(thought) and role in TEXT_INPUT:   # focus-click or contradiction
        return "reasoning_says_type_but_clicks"
    if name == "fill":
        v = str(args.get("value", "")).strip().lower()
        if v and v not in blob and not any(t in goal.lower() for t in re.findall(r"[a-z0-9]{3,}", v)):
            return "invented_fill"
    if name == "select_option":
        opts = args.get("options")
        opts = opts if isinstance(opts, list) else [opts]
        if any(str(o).strip().lower() not in blob for o in opts if str(o).strip()):
            return "hidden_option_value"
    if name == "click" and nxt_name == "fill" and str(nxt_args.get("bid", "")) == bid and role in TEXT_INPUT:
        return "click_before_fill"
    if name == "hover" and nxt_name == "click" and str(nxt_args.get("bid", "")) == bid:
        return "hover_before_click"
    if name in ("fill", "hover", "select_option") and prv_name == name and prv_args == args:
        return "exact_repeat"
    if src == "apurvaga/go-browse-wa":
        if name == "scroll":
            return "gobrowse_scroll"
        if name == "report_infeasible" and not KEEP_INFEASIBLE.search(str(args.get("reason", ""))):
            return "gobrowse_unfounded_giveup"
    return None


def _key(msgs_json: str) -> str:
    return hashlib.sha256(msgs_json.encode()).hexdigest()


def main() -> None:
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", nargs="*", default=NAMES)
    names = ap.parse_args().only
    DST.mkdir(parents=True, exist_ok=True)
    old_key = {}                      # old polished keys by (source, traj, step), to carry the verdicts over
    for name in NAMES:
        p = DST / f"{name}_rows.jsonl"
        if p.exists():
            for line in open(p, encoding="utf-8"):
                r = json.loads(line)
                old_key[_key(r["messages"])] = (r["source"], r["traj_id"], str(r["step"]))
    new_key = {}
    total = collections.Counter()
    for name in names:
        logs = {}
        ep_path = SRC / f"{name}_episodes.jsonl"
        for line in open(ep_path, encoding="utf-8"):
            e = json.loads(line)
            by = {}
            for entry in e.get("log", []):
                try:
                    by[int(entry["step"])] = entry
                except (KeyError, TypeError, ValueError):
                    pass
            logs[e.get("traj_id") or e.get("task_id")] = by
        shutil.copy(ep_path, DST / ep_path.name)
        kept = dropped = 0
        with open(DST / f"{name}_rows.jsonl", "w", encoding="utf-8") as fo:
            for line in open(SRC / f"{name}_rows.jsonl", encoding="utf-8"):
                r = json.loads(line)
                if r["traj_id"] in DROP_TRAJ:
                    dropped += 1
                    total["dropped_private_trajectory"] += 1
                    continue
                msgs = json.loads(r["messages"])
                u = msgs[1]["content"]
                head, page_block = u.split("\nPAGE:\n", 1)
                goal_line, hist = head.split("\n\nHISTORY:\n", 1)
                url_line, _, page = page_block.partition("\n")
                fn = msgs[2]["tool_calls"][0]["function"]
                args = json.loads(fn["arguments"])
                # env steps are 1-based and scripted: no trajectory-context rules there
                ctx = logs.get(r["traj_id"], {}) if name != "env" else {}
                page2, s1 = clean_page(page, args.get("bid"))
                if r["source"] in REAL_SITE:
                    page2, k = redact_private(page2, goal_line + " " + fn["arguments"])
                    total["private_redacted"] += k
                url2 = hide_secrets(url_line)
                hist2, s2 = rerender_history(hist, ctx)
                goal2 = "GOAL: " + webfmt.clean_goal(goal_line[len("GOAL: "):])
                total.update(s1)
                total.update(s2)
                total["goal_cleaned"] += goal2 != goal_line
                why = "bad_history" if hist2 is None else drop_reason(
                    fn["name"], args, r["source"], int(r["step"]), page2, goal2, hist2, msgs[2].get("content") or "",
                    ctx)
                if why:
                    dropped += 1
                    total["dropped_" + why] += 1
                    continue
                msgs[1]["content"] = f"{goal2}\n\nHISTORY:\n{hist2.rstrip()}\n\nPAGE:\n{url2}\n{page2}"
                r["messages"] = json.dumps(msgs, ensure_ascii=False)
                new_key[(r["source"], r["traj_id"], str(r["step"]))] = _key(r["messages"])
                fo.write(json.dumps(r, ensure_ascii=False) + "\n")
                kept += 1
        print(f"{name:12s} kept {kept}  dropped {dropped}")
    if VERDICTS.exists():                 # re-key the strict final-message verdicts
        shutil.copy(VERDICTS, VERDICTS.with_suffix(".jsonl.bak"))
        out, moved = [], 0
        for line in open(VERDICTS, encoding="utf-8"):
            d = json.loads(line)
            ident = old_key.get(d["key"])
            if ident and ident in new_key and ident[0] != "apurvaga/go-browse-wa":   # GB rows rebuilt
                d["key"] = new_key[ident]
                moved += 1
            out.append(d)
        with open(VERDICTS, "w", encoding="utf-8") as f:
            for d in out:
                f.write(json.dumps(d, ensure_ascii=False) + "\n")
        total["verdicts_rekeyed"] = moved
    print(dict(sorted(total.items())))


if __name__ == "__main__":
    main()
