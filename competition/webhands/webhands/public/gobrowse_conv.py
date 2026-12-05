"""Go-Browse (apurvaga/go-browse-wa-raw, MIT) -> canonical format, Qwen2.5-7B successful trajectories only.

Only Qwen2.5-7B-Instruct trajectories are kept: the Claude-3.7 and GPT-4o-mini runs are outputs of models
whose terms forbid using them to train other models. Internal EC2 / lab hosts are rewritten to stable
public-style names; escape junk and data URIs are removed; steps whose element id is missing from the tree,
unparseable / lenient / approximate actions, and repeated noops are dropped; identical goals are deduped
(shortest trajectory kept). Original thoughts are kept as `src_thought` for audits only.
"""

from __future__ import annotations

import collections
import hashlib
import json
import re
import statistics
from pathlib import Path
from typing import Iterator

from webhands.public.canon import canon_action, clean_text, has_bid, normalize_axtree, role_ok
from webhands.public.loaders import RAW, iter_parquet_rows, parse_call_action
from webhands.public.mind2web_conv import prune

LICENSE = "MIT"
KEEP_MODELS = ("Qwen/Qwen2.5-7B-Instruct",)
PORT_HOST = {"7770": "shop.example", "7780": "admin.shop.example", "9999": "forum.example", "8023": "gitlab.example",
             "3000": "map.example", "8888": "wiki.example", "4399": "home.example", "8080": "tiles.map.example"}
_HOST = re.compile(r"(https?://)(ec2-[0-9-]+\.[a-z0-9.-]*amazonaws\.com|ogma\.lti\.cs\.cmu\.edu|[0-9]{1,3}(?:\.[0-9]{1,3}){3}):(\d+)")
SITE_DOMAIN = {"shopping": "Shopping", "shopping_admin": "Admin/CMS", "gitlab": "Developer", "reddit": "Social/Forum",
               "map": "Maps/Travel"}


def fix_hosts(s: str | None) -> str | None:
    if s is None:
        return None
    return _HOST.sub(lambda m: m.group(1) + PORT_HOST.get(m.group(3), f"app{m.group(3)}.example"), s)


def _files() -> list[Path]:
    full = sorted((RAW / "gobrowse" / "go-browse-wa-raw-json").glob("*.parquet"))
    return full or sorted((RAW / "gobrowse" / "go-browse-wa-raw").glob("*.parquet"))


def _rows() -> Iterator[dict]:
    for p in _files():
        for r in iter_parquet_rows([p], columns=["__key__", "json"], batch_size=64):
            j = r.get("json") or {}
            if isinstance(j, str):
                j = json.loads(j)
            j["__key__"] = r.get("__key__")
            yield j


def _trajs() -> Iterator[list[dict]]:
    buf, key = [], None
    for r in _rows():
        td, sd = r.get("traj_data") or {}, r.get("step_data") or {}
        k = ((r.get("node_data") or {}).get("node_url"), td.get("goal"), td.get("traj_num"))
        if buf and (k != key or sd.get("step_number") == 0):
            yield buf
            buf = []
        key = k
        buf.append(r)
    if buf:
        yield buf


def convert(stats: dict | None = None) -> Iterator[dict]:
    stats = stats if stats is not None else {}
    c = stats.setdefault("counts", collections.Counter())
    drops = stats.setdefault("drops", collections.Counter())
    lens = stats.setdefault("len_after", [])
    best: dict[str, dict] = {}
    for rows in _trajs():
        t0 = rows[0]
        td, gd = t0.get("traj_data") or {}, t0.get("graph_data") or {}
        model = (((t0.get("step_data") or {}).get("misc") or {}).get("agent_config") or {}).get("model_id")
        c["trajs_total"] += 1
        c[f"model:{model}|success:{td.get('success')}"] += 1
        if model not in KEEP_MODELS:
            continue
        if not td.get("success"):
            continue
        c["qwen_success"] += 1
        goal = clean_text(fix_hosts(td.get("goal")))
        if not goal:
            drops["no_goal"] += 1
            continue
        steps, all_actions, prev_noop = [], [], False
        for r in rows:
            sd = r.get("step_data") or {}
            i = sd.get("step_number")
            raw = fix_hosts(sd.get("parsed_action"))
            act = canon_action(parse_call_action(raw))
            all_actions.append({"orig_step": i, "raw": raw, "action": act})
            c["steps_total"] += 1
            if act is None:
                drops["unparseable_or_approx"] += 1
                continue
            if act["name"] == "noop":
                if prev_noop:
                    drops["repeated_noop"] += 1
                    continue
                prev_noop = True
            else:
                prev_noop = False
            raw_obs = (sd.get("obs") or {}).get("axtree_txt") or ""
            obs = normalize_axtree(fix_hosts(raw_obs)) if raw_obs else ""
            if not obs:
                drops["no_obs"] += 1
                continue
            bid = act["args"].get("bid")
            if bid is not None and not has_bid(obs, bid):
                drops["bid_not_in_tree"] += 1
                continue
            obs = prune(obs)
            if bid is not None and not has_bid(obs, bid):
                drops["target_pruned_by_budget"] += 1
                continue
            if not role_ok(act, obs):
                drops["target_role_mismatch"] += 1
                continue
            if act["name"] == "select_option" and act["args"]["options"].strip().lower() not in obs.lower():
                drops["option_not_visible"] += 1
                continue
            for k in ("url", "text", "reason"):
                if k in act["args"]:
                    act["args"][k] = fix_hosts(act["args"][k])
            m = re.search(r"url='([^']*)'", obs.split("\n", 1)[0])
            lens.append(len(obs))
            steps.append({"url": m.group(1) if m else None, "obs_text": obs, "obs_kind": "axtree", "action": act,
                          "raw_action": raw, "thought": None, "src_thought": clean_text(sd.get("thought")),
                          "orig_step": i, "last_action_error": clean_text((sd.get("obs") or {}).get("last_action_error"))})
        if not steps:
            drops["traj_no_steps"] += 1
            continue
        site = gd.get("domain")
        node_url = fix_hosts((t0.get("node_data") or {}).get("node_url"))
        digest = hashlib.md5(json.dumps([node_url, goal, td.get("traj_num")]).encode()).hexdigest()[:10]
        rec = {"source": "go-browse-wa", "traj_id": f"go-browse-wa:{site}:{digest}", "site": site,
               "domain": SITE_DOMAIN.get(site), "goal": goal, "success": True, "license": LICENSE, "steps": steps,
               "meta": {"model_id": model, "judge_status": (((td.get("misc") or {}).get("evaluation_info") or {})
                                                            .get("output") or {}).get("status"),
                        "node_url": node_url, "n_actions": len(rows), "complete": len(steps) == len(rows),
                        "all_actions": all_actions}}
        key = goal.lower()
        if key in best:
            drops["duplicate_goal"] += 1
            if len(rec["steps"]) < len(best[key]["steps"]):
                best[key] = rec
        else:
            best[key] = rec
    stats["kept_trajs"] = len(best)
    stats["kept_steps"] = sum(len(r["steps"]) for r in best.values())
    yield from best.values()


def summarize(stats: dict) -> str:
    xs = sorted(stats.get("len_after") or [0])
    c = stats.get("counts", {})
    models = {k: v for k, v in c.items() if k.startswith("model:")}
    return (f"go-browse: trajectories seen {c.get('trajs_total', 0)}, qwen successes {c.get('qwen_success', 0)}, kept "
            f"{stats.get('kept_trajs', 0)} trajectories / {stats.get('kept_steps', 0)} steps (of "
            f"{c.get('steps_total', 0)} qwen-success steps); drops {dict(stats.get('drops', {}))}\n"
            f"  by model/success: {models}\n"
            f"  chars after normalizing: median {statistics.median(xs):,.0f} / p90 {xs[int(len(xs) * 0.9)]:,} / "
            f"max {xs[-1]:,}")
