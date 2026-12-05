"""Load generated content packs (normalized) and split entity pools into train/test by hash."""

from __future__ import annotations

import hashlib
import json
import pathlib
import random
from functools import lru_cache

from webhands.textnorm import norm_obj

PACKS = pathlib.Path(__file__).resolve().parent / "content" / "packs"
POOL_SALT = "webhands-pool-split-v1"
TEST_THEMES = {"C"}          # wording set held out for test
TRAIN_THEMES = ("A", "B")


@lru_cache(maxsize=None)
def pack(name: str) -> dict:
    raw = json.loads((PACKS / f"{name}.json").read_text(encoding="utf-8"))
    return {"generated_by": raw.get("generated_by"), "data": norm_obj(raw["data"])}


def data(name: str):
    return pack(name)["data"]


def pool_split(text: str) -> str:
    h = int(hashlib.sha256(f"{POOL_SALT}|{text.lower()}".encode()).hexdigest()[:8], 16)
    return "test" if h % 5 == 0 else "train"


def pool(name: str, split: str) -> list[dict]:
    """Entities for a split. Test tasks use only test-pool entities (held-out values)."""
    rows = data(name)
    key = {"people": lambda r: f"{r['first']} {r['last']}", "billers": lambda r: r["name"],
           "merchants": lambda r: r["name"], "clinics": lambda r: r["name"],
           "newsletters": lambda r: r["sender"]}[name]
    want = "test" if split == "test" else "train"
    return [r for r in rows if pool_split(key(r)) == want]


def copy(site: str, theme: str) -> dict:
    return data(f"copy_{site}")[theme]


def emails(kind: str) -> list[dict]:
    return data(f"email_{kind}")


def replies(kind: str) -> list[str]:
    return data(f"reply_{kind}")


def goals(gid: str) -> dict:
    return data(f"goals_{gid}")


def env_message(key: str, rng: random.Random) -> str:
    return rng.choice(data("env_messages")[key])


def system_prompt() -> str:
    return data("system")["system_prompt"]


def tool_schemas() -> list[dict]:
    """OpenAI-style tool schemas; wording from the generated pack, types from content_spec."""
    from webhands.content_spec import TOOLS_SPEC
    gen = data("system")["tools"]
    tools = []
    for name, spec in TOOLS_SPEC.items():
        props = {p: {"type": t[0], "description": gen[name]["params"][p]} for p, t in spec["params"].items()}
        tools.append({"type": "function", "function": {
            "name": name, "description": gen[name]["description"],
            "parameters": {"type": "object", "properties": props, "required": list(spec["params"])}}})
    return tools


def provenance() -> dict:
    out = {}
    for p in sorted(PACKS.glob("*.json")):
        if p.stem.startswith("pool_"):
            continue
        out[p.stem] = pack(p.stem)["generated_by"]
    return out
