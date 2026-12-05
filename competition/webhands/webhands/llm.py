"""OpenAI-compatible client for licence-clean open models (OpenRouter / Baseten), with a disk cache.

Every request and response is cached under cache/llm/<sha>.json so runs are reproducible and the raw
generator outputs can be published with the dataset (competition rule: publish which models generated
the data and how).
"""

from __future__ import annotations

import hashlib
import json
import os
import pathlib
import threading
import time
from dataclasses import dataclass, field
from typing import Any

from openai import OpenAI

ROOT = pathlib.Path(__file__).resolve().parents[1]
CACHE_DIR = ROOT / "cache" / "llm"
ENV_FILE = pathlib.Path.home() / ".halo.env"

ENDPOINTS = {
    "openrouter": ("https://openrouter.ai/api/v1", "OPENROUTER_API_KEY"),
    "baseten": ("https://inference.baseten.co/v1", "BASETEN_API_KEY"),
}

# Models whose outputs may be used as training data and published, with the licence/terms basis
# (checked 2026-12-04; see halo-notes/dataset-plan/07-teacher-choice.md).
LICENCE_CLEAN = {
    "openai/gpt-oss-20b": "Apache-2.0 weights",
    "openai/gpt-oss-120b": "Apache-2.0 weights",
    "deepseek/deepseek-v4.1-flash-1017": "MIT weights; DeepSeek Open Platform ToS 4.2 allows training other models on outputs",
    "xiaomi/mimo-v2.6-pro": "MIT weights",
    "deepseek-ai/DeepSeek-V4.1-Flash-1017": "MIT weights; DeepSeek ToS 4.2 (served by Baseten)",
    "deepseek-ai/DeepSeek-V4.1-Flash-1017-Fast": "MIT weights; DeepSeek ToS 4.2 (served by Baseten)",
}


def load_env(path: pathlib.Path = ENV_FILE) -> None:
    """Load KEY=VALUE lines from the private env file without printing anything."""
    if not path.exists():
        return
    for raw in path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        os.environ.setdefault(key.strip(), value.strip())


@dataclass
class Reply:
    content: str
    reasoning: str
    tool_calls: list[dict]
    model: str
    provider: str | None
    usage: dict
    finish_reason: str | None = None
    cached: bool = False
    raw: dict = field(default_factory=dict)


class LLM:
    """Thin chat wrapper. `or_provider` pins OpenRouter providers (e.g. ["DeepInfra"])."""

    _lock = threading.Lock()
    spent_usd = 0.0

    def __init__(
        self,
        model: str,
        endpoint: str = "openrouter",
        or_provider: list[str] | None = None,
        temperature: float = 1.0,
        max_tokens: int = 2048,
        reasoning_effort: str | None = None,
        require_licence_clean: bool = True,
    ):
        if require_licence_clean and model not in LICENCE_CLEAN:
            raise ValueError(f"{model} is not on the licence-clean list for training data")
        load_env()
        base_url, key_var = ENDPOINTS[endpoint]
        key = os.environ.get(key_var)
        if not key:
            raise RuntimeError(f"{key_var} missing from {ENV_FILE}")
        self.client = OpenAI(base_url=base_url, api_key=key, timeout=180, max_retries=0)
        self.model = model
        self.endpoint = endpoint
        self.or_provider = or_provider
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.reasoning_effort = reasoning_effort

    def _request(self, messages, tools, seed, extra) -> dict:
        req: dict[str, Any] = {
            "model": self.model,
            "messages": messages,
            "temperature": self.temperature,
            "max_tokens": self.max_tokens,
        }
        if tools:
            req["tools"] = tools
            req["tool_choice"] = "auto"
        if seed is not None:
            req["seed"] = seed
        body: dict[str, Any] = {}
        if self.endpoint == "openrouter":
            if self.reasoning_effort:
                body["reasoning"] = {"effort": self.reasoning_effort}
            if self.or_provider:
                body["provider"] = {"order": self.or_provider, "allow_fallbacks": True}
            body["usage"] = {"include": True}
        elif self.reasoning_effort:
            req["reasoning_effort"] = self.reasoning_effort
        body.update(extra or {})
        return {"req": req, "body": body}

    def cached(self, messages: list[dict], tools: list[dict] | None = None, seed: int | None = None,
               extra: dict | None = None) -> Reply | None:
        """The cached reply for this exact request, or None (never calls the API)."""
        spec = self._request(messages, tools, seed, extra)
        key = hashlib.sha256(json.dumps([self.endpoint, spec], sort_keys=True).encode()).hexdigest()
        path = CACHE_DIR / key[:2] / f"{key}.json"
        if path.exists():
            return Reply(**json.loads(path.read_text(encoding="utf-8"))["reply"], cached=True)
        return None

    def chat(
        self,
        messages: list[dict],
        tools: list[dict] | None = None,
        seed: int | None = None,
        cache: bool = True,
        extra: dict | None = None,
        tries: int = 5,
    ) -> Reply:
        spec = self._request(messages, tools, seed, extra)
        key = hashlib.sha256(json.dumps([self.endpoint, spec], sort_keys=True).encode()).hexdigest()
        path = CACHE_DIR / key[:2] / f"{key}.json"
        if cache and path.exists():
            data = json.loads(path.read_text(encoding="utf-8"))
            return Reply(**data["reply"], cached=True)
        last_err: Exception | None = None
        for attempt in range(tries):
            try:
                resp = self.client.chat.completions.create(**spec["req"], extra_body=spec["body"] or None)
                break
            except Exception as err:  # network / rate limit / provider error
                last_err = err
                time.sleep(min(60, 2 ** attempt * 3))
        else:
            raise RuntimeError(f"LLM call failed after {tries} tries: {last_err}")
        raw = resp.model_dump()
        choice = raw["choices"][0]
        msg = choice.get("message") or {}
        reasoning = msg.get("reasoning") or msg.get("reasoning_content") or ""
        tool_calls = []
        for tc in msg.get("tool_calls") or []:
            fn = tc.get("function") or {}
            tool_calls.append({"name": fn.get("name"), "arguments": fn.get("arguments") or "{}"})
        usage = raw.get("usage") or {}
        cost = usage.get("cost") or 0.0
        with LLM._lock:
            LLM.spent_usd += float(cost or 0.0)
        reply = Reply(
            content=msg.get("content") or "",
            reasoning=reasoning,
            tool_calls=tool_calls,
            model=raw.get("model") or self.model,
            provider=raw.get("provider"),
            usage=usage,
            finish_reason=choice.get("finish_reason"),
        )
        if cache:
            path.parent.mkdir(parents=True, exist_ok=True)
            record = {"request": spec, "reply": {k: v for k, v in reply.__dict__.items() if k not in ("cached", "raw")}}
            path.write_text(json.dumps(record, ensure_ascii=False), encoding="utf-8")
        return reply


def extract_json(text: str) -> Any:
    """Parse the first JSON object/array in a model reply (tolerates ```json fences)."""
    t = text.strip()
    if t.startswith("```"):
        t = t.split("\n", 1)[1] if "\n" in t else t
        t = t.rsplit("```", 1)[0]
    start = min([i for i in (t.find("{"), t.find("[")) if i != -1], default=-1)
    if start == -1:
        raise ValueError("no JSON found")
    depth, in_str, esc = 0, False, False
    opener = t[start]
    closer = "}" if opener == "{" else "]"
    for i in range(start, len(t)):
        c = t[i]
        if in_str:
            if esc:
                esc = False
            elif c == "\\":
                esc = True
            elif c == '"':
                in_str = False
            continue
        if c == '"':
            in_str = True
        elif c == opener:
            depth += 1
        elif c == closer:
            depth -= 1
            if depth == 0:
                return json.loads(t[start : i + 1])
    raise ValueError("unterminated JSON")
