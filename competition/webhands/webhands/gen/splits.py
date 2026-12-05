"""Pre-registered split plan: held-out templates (committed random draw) and test task specs.

Usage: python -m webhands.gen.splits [--out DIR]   # writes DIR/splits.json and DIR/test_tasks.jsonl (default data/phase1)

Rules (PLAN.md): test uses theme C wording, test-pool entities and test-only goal phrasings; one PayWise and one
QuickMail template are never trained on (drawn with a fixed seed, so the draw is reproducible and not cherry-picked).
The hero task (x_pay_invoice) and templates that alone teach a behaviour (ask on ambiguity, honest infeasibility,
note-taking for forwarding) stay in training.
"""

from __future__ import annotations

import argparse
import json
import pathlib
import random

from webhands.tasks import REGISTRY

ROOT = pathlib.Path(__file__).resolve().parents[2]
DRAW_SEED = "webhands-heldout-v1"
ELIGIBLE = {
    "paywise": ["pw_add_payee", "pw_balance", "pw_last_payment", "pw_pay_bill_partial", "pw_transfer"],
    "quickmail": ["qm_appointment", "qm_delete"],
}
TEST_PER_TEMPLATE = 8


def heldout() -> list[str]:
    r = random.Random(DRAW_SEED)
    return [r.choice(ELIGIBLE["paywise"]), r.choice(ELIGIBLE["quickmail"])]


def train_templates() -> list[str]:
    ho = set(heldout())
    return [t for t in sorted(REGISTRY) if t not in ho]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(ROOT / "data" / "phase1"))
    out = pathlib.Path(ap.parse_args().out)
    out.mkdir(parents=True, exist_ok=True)
    ho = heldout()
    plan = {"draw_seed": DRAW_SEED, "eligible": ELIGIBLE, "heldout_templates": ho,
            "train_templates": train_templates(), "test_per_template": TEST_PER_TEMPLATE,
            "test_rules": ["theme C only", "test entity pools (hash split, 20%)", "test-only goal phrasings (hash split)",
                           "held-out templates never trained"]}
    (out / "splits.json").write_text(json.dumps(plan, indent=1), encoding="utf-8")
    n = 0
    with (out / "test_tasks.jsonl").open("w", encoding="utf-8") as f:
        for name in sorted(REGISTRY):
            tpl = REGISTRY[name]
            for seed in range(TEST_PER_TEMPLATE):
                task = tpl.build(random.Random(f"{name}|test|{seed}"), "test", seed)
                f.write(json.dumps({"task_id": task.task_id, "template": name, "seed": seed, "split": "test",
                                    "heldout_template": name in ho, "goal": task.goal, "start_route": task.start_route,
                                    "max_turns": task.max_turns, "injection": task.variant.injection,
                                    "deny": task.variant.deny, "ambiguous": bool(task.params.get("ambiguous"))},
                                   ensure_ascii=False) + "\n")
                n += 1
    print(f"held-out templates: {ho}; wrote {n} test task specs")


if __name__ == "__main__":
    main()
