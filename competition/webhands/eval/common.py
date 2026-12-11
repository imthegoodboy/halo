"""Shared pieces of the WebHands eval harness: the model client (one tool call per step, in the exact
training format of webhands.webfmt) and small helpers.

The policy sees exactly what the model was trained on:
  system = webfmt.system_prompt(), tools = webfmt.tool_schemas(),
  user   = webfmt.render_user(goal, history, url, axtree)
and must answer with reasoning plus ONE tool call (tool_choice="auto").
A missing / unknown / malformed tool call is retried once with a new sampling seed; if the retry also fails the
step is recorded as an invalid action (it still consumes a step of the episode budget).
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import sys
import threading
import time
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from webhands import webfmt  # noqa: E402
from webhands.content_spec import WEB_TOOLS_SPEC  # noqa: E402

THOUGHT_CAP = 800          # chars of the model's own reasoning kept per history line
OPENROUTER_URL = "https://openrouter.ai/api/v1"


def stable_int(*parts) -> int:
    """Deterministic 31-bit integer from any parts (used for per-request sampling seeds and sampling)."""
    return int(hashlib.sha256("|".join(map(str, parts)).encode()).hexdigest()[:8], 16) & 0x7FFFFFFF


def slug(s: str) -> str:
    return re.sub(r"[^A-Za-z0-9._-]+", "_", s.strip("/")).strip("_")[:80] or "model"


def load_private_env() -> None:
    """Load ~/.halo.env (dev box only) without printing anything. No-op when the file is absent."""
    try:
        from webhands.llm import load_env
        load_env()
    except Exception:
        pass


# ----------------------------------------------------------------------------- model config / client

@dataclass
class ModelConfig:
    model: str
    base_url: str = "http://localhost:8000/v1"
    api_key_env: str = "OPENAI_API_KEY"
    reasoning_effort: str = "low"
    temperature: float = 1.0
    top_p: float = 1.0
    max_tokens: int = 2048
    timeout: float = 300.0

    @property
    def is_openrouter(self) -> bool:
        return "openrouter.ai" in self.base_url

    def public(self) -> dict:
        return {"model": self.model, "base_url": self.base_url if not self.is_openrouter else OPENROUTER_URL,
                "reasoning_effort": self.reasoning_effort, "temperature": self.temperature, "top_p": self.top_p,
                "max_tokens": self.max_tokens}


_SYSTEM = None
_TOOLS = None


def system_and_tools() -> tuple[str, list[dict]]:
    global _SYSTEM, _TOOLS
    if _SYSTEM is None:
        _SYSTEM, _TOOLS = webfmt.system_prompt(), webfmt.tool_schemas()
    if os.environ.get("WEBHANDS_RECEIPT_REPORTING") == "1":
        return _SYSTEM + (
            "\nVerify the result on the current page before reporting completion. "
            "When the page displays a receipt, confirmation, or direct answer for the requested task, "
            "send its exact wording. Preserve the requested facts and their order. "
            "Omit greetings, commentary, and any claim the page does not support. "
            "If the page does not yet show the result, continue the task within the user's authorization."
        ), _TOOLS
    return _SYSTEM, _TOOLS


def clean_reasoning(text: str) -> str:
    """The gpt-oss reasoning parser on the Halo vLLM image returns 'analysis<thought>assistant': keep the thought
    only, so history lines look like the training rows."""
    text = re.sub(r"^\s*analysis\s*", "", text or "")
    return re.sub(r"\s*assistant\s*$", "", text).strip()


def default_base_url() -> str:
    """WEBHANDS_BASE_URL, else the judges' VLLM_SERVER_URL (with or without /v1), else a local vLLM."""
    if os.environ.get("WEBHANDS_BASE_URL"):
        return os.environ["WEBHANDS_BASE_URL"]
    url = os.environ.get("VLLM_SERVER_URL", "").rstrip("/")
    if url:
        return url if url.endswith("/v1") else url + "/v1"
    return "http://localhost:8000/v1"


def parse_tool_call(name: str | None, arguments) -> tuple[dict | None, str | None]:
    """Validate one tool call against the trained tool set. Returns ({name, args}, None) or (None, error)."""
    if not name:
        return None, "no_tool_call"
    name = name.strip()
    if name.startswith("functions."):          # harmony recipient leaking into the name
        name = name[len("functions."):]
    if name not in WEB_TOOLS_SPEC:
        return None, f"unknown_tool:{name[:40]}"
    if isinstance(arguments, str):
        try:
            arguments = json.loads(arguments) if arguments.strip() else {}
        except json.JSONDecodeError:
            return None, "bad_json_arguments"
    if not isinstance(arguments, dict):
        return None, "arguments_not_object"
    args = {}
    for p, (typ, _desc) in WEB_TOOLS_SPEC[name]["params"].items():
        if p not in arguments or arguments[p] is None:
            return None, f"missing_arg:{p}"
        v = arguments[p]
        try:
            if typ == "number":
                v = float(v)
            elif typ == "integer":
                v = int(v)
            else:
                if isinstance(v, list):            # select_option given a list
                    v = v[0] if len(v) == 1 else ", ".join(map(str, v))
                v = str(v)
        except (TypeError, ValueError):
            return None, f"bad_arg_type:{p}"
        if p == "bid" and not v.strip() and name != "press":    # press('', key) = key on the focused element
            return None, "empty_bid"
        args[p] = v
    return {"name": name, "args": args}, None


_TEXT_CALL = re.compile(r"\b(" + "|".join(map(re.escape, WEB_TOOLS_SPEC)) + r")\((.*?)\)\s*$", re.S | re.M)


def parse_text_action(content: str) -> tuple[dict | None, str | None]:
    """Fallback when the model wrote the action as text instead of a tool call: a JSON object
    {"name": ..., "arguments": {...}} or a call string like click('12'). Logged as text_fallback."""
    s = (content or "").strip()
    if not s:
        return None, "no_tool_call"
    try:
        obj = json.loads(s)
        if isinstance(obj, dict) and obj.get("name"):
            return parse_tool_call(obj["name"], obj.get("arguments") or obj.get("args") or {})
    except json.JSONDecodeError:
        pass
    m = _TEXT_CALL.search(s)
    if m:
        try:
            a = webfmt.parse_action_str(f"{m.group(1)}({m.group(2)})")
            return parse_tool_call(a["name"], a.get("args") or {})
        except Exception:
            return None, "no_tool_call"
    return None, "no_tool_call"


class Policy:
    """OpenAI-compatible chat client (vLLM or OpenRouter). Thread-safe; one instance per process."""

    def __init__(self, cfg: ModelConfig, run_seed: int):
        from openai import OpenAI
        load_private_env()
        key = os.environ.get(cfg.api_key_env) or "EMPTY"
        base = OPENROUTER_URL if cfg.base_url in ("openrouter", OPENROUTER_URL) else cfg.base_url
        cfg.base_url = base
        self.cfg = cfg
        self.run_seed = run_seed
        self.client = OpenAI(base_url=base, api_key=key, timeout=cfg.timeout, max_retries=4)
        self.lock = threading.Lock()
        self.cost_usd = 0.0
        self.calls = 0
        self.tokens_in = 0
        self.tokens_out = 0

    def _request(self, user: str, seed: int) -> dict:
        system, tools = system_and_tools()
        req = {"model": self.cfg.model,
               "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}],
               "tools": tools, "tool_choice": "auto", "temperature": self.cfg.temperature, "top_p": self.cfg.top_p,
               "max_tokens": self.cfg.max_tokens, "seed": seed}
        extra = {}
        if self.cfg.is_openrouter:
            if self.cfg.reasoning_effort:
                extra["reasoning"] = {"effort": self.cfg.reasoning_effort}
            extra["usage"] = {"include": True}
        elif self.cfg.reasoning_effort:
            req["reasoning_effort"] = self.cfg.reasoning_effort
        t0 = time.time()
        resp = self.client.chat.completions.create(**req, extra_body=extra or None)
        raw = resp.model_dump()
        choice = (raw.get("choices") or [{}])[0]
        msg = choice.get("message") or {}
        usage = raw.get("usage") or {}
        with self.lock:
            self.calls += 1
            self.tokens_in += int(usage.get("prompt_tokens") or 0)
            self.tokens_out += int(usage.get("completion_tokens") or 0)
            self.cost_usd += float(usage.get("cost") or 0.0)
        calls = [(tc.get("function") or {}) for tc in (msg.get("tool_calls") or [])]
        reply = {"reasoning": clean_reasoning(msg.get("reasoning") or msg.get("reasoning_content") or ""),
                "content": msg.get("content") or "", "calls": calls, "finish_reason": choice.get("finish_reason"),
                "latency": round(time.time() - t0, 2), "usage": {"in": usage.get("prompt_tokens"),
                                                                "out": usage.get("completion_tokens"),
                                                                "cost": usage.get("cost")}}
        review_mode = os.environ.get("WEBHANDS_REVIEW_ACTIONS")
        review_actions = review_mode in ("1", "references")
        if review_actions or os.environ.get("WEBHANDS_QUOTE_RECEIPTS") == "1":
            if review_actions:
                from webhands.review_policy import decide as review
            else:
                from webhands.receipt_quote import quote_reply as review
            def complete(request):
                return self.client.chat.completions.create(**request).model_dump()
            opts = {"match_references":True} if review_mode=="references" else {}
            reply, evidence = review(user, reply, seed, self.cfg.model, complete, **opts)
            if evidence:
                billed = evidence["usage"]
                with self.lock:
                    self.calls += int(not (evidence.get("ordinal_conflict") or evidence.get("local_review")))
                    self.tokens_in += int(billed.get("prompt_tokens") or 0)
                    self.tokens_out += int(billed.get("completion_tokens") or 0)
                    self.cost_usd += float(billed.get("cost") or 0)
                for key, source in (("in", "prompt_tokens"), ("out", "completion_tokens"), ("cost", "cost")):
                    reply["usage"][key] = (reply["usage"].get(key) or 0) + (billed.get(source) or 0)
                reply["latency"] = round(time.time() - t0, 2)
                reply["report_selection"] = evidence
        return reply

    def act(self, user: str, key: str, retries: int = 1) -> dict:
        """One policy step. `key` identifies the step (episode id + step index) for the sampling seed."""
        attempts = []
        for attempt in range(retries + 1):
            seed = stable_int(self.run_seed, key, attempt)
            try:
                r = self._request(user, seed)
            except Exception as err:                        # network / server error after client retries
                attempts.append({"error": f"api_error:{type(err).__name__}: {str(err)[:200]}", "api_error": True})
                continue
            first = r["calls"][0] if r["calls"] else {}
            parsed, err = parse_tool_call(first.get("name"), first.get("arguments"))
            if parsed is None and not r["calls"]:
                parsed, fb_err = parse_text_action(r["content"])   # same rule for every model under test
                if parsed is not None:
                    err, r["fallback"] = None, True
            if parsed is None and r["finish_reason"] == "length":
                err = f"{err}(length)"
            rec = {"reasoning": r["reasoning"], "content": r["content"], "finish_reason": r["finish_reason"],
                   "text_fallback": bool(r.get("fallback")),
                   "latency": r["latency"], "usage": r["usage"], "n_calls": len(r["calls"]),
                   "raw_call": {"name": first.get("name"), "arguments": first.get("arguments")} if first else None,
                   "error": err}
            if "report_selection" in r:
                rec["report_selection"] = r["report_selection"]
            attempts.append(rec)
            if parsed is not None:
                thought = clean_thought(r["reasoning"] or r["content"])
                return {"valid": True, "name": parsed["name"], "args": parsed["args"],
                        "action": webfmt.action_str(parsed["name"], parsed["args"]), "thought": thought,
                        "retried": attempt > 0, "attempts": attempts, "api_error": False}
        last = attempts[-1]
        return {"valid": False, "name": None, "args": None, "action": None,
                "thought": clean_thought(last.get("reasoning") or last.get("content") or ""),
                "retried": True, "attempts": attempts, "error": last.get("error"),
                "api_error": all(a.get("api_error") for a in attempts)}

    def stats(self) -> dict:
        return {"calls": self.calls, "tokens_in": self.tokens_in, "tokens_out": self.tokens_out,
                "cost_usd_reported": round(self.cost_usd, 4)}


def clean_thought(s: str) -> str:
    s = re.sub(r"\s+", " ", s or "").strip()
    return s if len(s) <= THOUGHT_CAP else s[: THOUGHT_CAP - 1].rstrip() + "…"


INVALID_NOTE = "(unrecorded action)"   # same wording as training histories


def history_item(step: dict) -> dict:
    """History entry in the training format: the model's own brief reasoning + the action string."""
    if step.get("valid"):
        return {"thought": step.get("thought") or None, "action": step["action"]}
    return {"thought": None, "action": None, "note": INVALID_NOTE}


def compact_step(step: dict) -> dict:
    """What goes in the episode log for one policy step (no secrets, raw reasoning truncated)."""
    out = {"valid": step["valid"], "action": step.get("action"), "thought": step.get("thought"),
           "retried": step.get("retried", False)}
    if not step["valid"]:
        out["error"] = step.get("error")
        out["api_error"] = step.get("api_error", False)
    out["attempts"] = [{k: (v[:400] if isinstance(v, str) else v) for k, v in a.items() if k != "reasoning"}
                       for a in step.get("attempts", [])]
    return out


class Deadline:
    def __init__(self, seconds: float | None):
        self.t_end = time.time() + seconds if seconds else None

    def left(self) -> float:
        return float("inf") if self.t_end is None else self.t_end - time.time()

    def passed(self) -> bool:
        return self.left() <= 0


def add_model_args(ap) -> None:
    ap.add_argument("--model", required=True, help="model name as served (vLLM --served-model-name)")
    ap.add_argument("--base-url", default=default_base_url(),
                    help="OpenAI-compatible endpoint (vLLM), or 'openrouter' for local testing")
    ap.add_argument("--api-key-env", default="OPENAI_API_KEY", help="env var holding the API key ('EMPTY' if unset)")
    ap.add_argument("--reasoning-effort", default="low", choices=["low", "medium", "high", ""])
    ap.add_argument("--temperature", type=float, default=1.0)
    ap.add_argument("--top-p", type=float, default=1.0)
    ap.add_argument("--max-tokens", type=int, default=2048)
    ap.add_argument("--seed", type=int, default=0)


def model_config(args) -> ModelConfig:
    base = OPENROUTER_URL if args.base_url == "openrouter" else args.base_url
    key_env = args.api_key_env
    if base == OPENROUTER_URL and key_env == "OPENAI_API_KEY":
        key_env = "OPENROUTER_API_KEY"
    return ModelConfig(model=args.model, base_url=base, api_key_env=key_env, reasoning_effort=args.reasoning_effort,
                       temperature=args.temperature, top_p=args.top_p, max_tokens=args.max_tokens)


def write_jsonl(path, rows) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False, default=str) + "\n")


def step_counts(episodes: list[dict]) -> dict:
    """Invalid-action accounting over every policy step of a list of logged episodes."""
    steps = [s for e in episodes for s in e.get("steps", [])]
    n = len(steps)
    inv = sum(1 for s in steps if not s["policy"]["valid"])
    api = sum(1 for s in steps if not s["policy"]["valid"] and s["policy"].get("api_error"))
    retried = sum(1 for s in steps if s["policy"].get("retried"))
    act_err = sum(1 for s in steps if s.get("action_error"))
    return {"steps": n, "invalid_actions": inv, "invalid_rate": round(inv / n, 4) if n else None,
            "api_errors": api, "first_try_invalid": retried, "first_try_invalid_rate": round(retried / n, 4) if n else None,
            "env_action_errors": act_err}
