"""Fail closed on stale, wrong-model or incomplete judge evaluation reports."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

BROWSER = ("sites", "mind2web", "miniwob")
SPLITS = ("cross_task", "cross_website", "cross_domain")


def complete(summary: dict, expected: int, count_key: str) -> bool:
    return (isinstance(summary, dict) and summary.get("complete") is True
            and type(expected) is int and expected > 0 and not summary.get("error") and not summary.get("skipped")
            and type(summary.get(count_key)) is int and summary.get(count_key) == summary.get("planned") == expected)


def verify_browser(report: dict, model: str, seed: int, expected: tuple[str, ...]) -> None:
    config, args, benchmarks = (report.get(k) for k in ("model", "args", "benchmarks"))
    if (not isinstance(config, dict) or config.get("model") != model
            or type(report.get("seed")) is not int or report["seed"] != seed):
        raise ValueError("Browser report model or seed does not match the requested run")
    if not expected or len(set(expected)) != len(expected) or set(expected) - set(BROWSER):
        raise ValueError("Unknown, duplicate or empty browser suite")
    if not isinstance(benchmarks, dict) or set(benchmarks) != set(expected) or not isinstance(args, dict):
        raise ValueError("Browser report is missing its requested benchmarks or arguments")
    if "sites" in expected and not complete(benchmarks["sites"], args.get("sites_tasks", 0) or 73, "episodes"):
        raise ValueError("Incomplete practice-site results")
    if "mind2web" in expected:
        m2w = benchmarks["mind2web"]
        if not isinstance(m2w, dict) or not all(complete(m2w.get(s), args.get("m2w_steps", 300), "n") for s in SPLITS):
            raise ValueError("Incomplete Mind2Web results")
    if "miniwob" in expected:
        tasks = args.get("mw_tasks", 0) or 125
        if not complete(benchmarks["miniwob"], tasks * args.get("mw_episodes", 3), "episodes"):
            raise ValueError("Incomplete MiniWoB++ results")


def verify_general(report: dict, model: str, seed: int) -> None:
    if report.get("model") != model or type(report.get("seed")) is not int or report["seed"] != seed:
        raise ValueError("General report model or seed does not match the requested run")
    for name in ("gsm8k", "mmlu"):
        result = report.get(name)
        if (not isinstance(result, dict) or result.get("n") != 250 or result.get("api_errors") != 0
                or type(result.get("accuracy")) not in (int, float) or not 0 <= result["accuracy"] <= 100):
            raise ValueError(f"Incomplete general-skills results: {name}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("kind", choices=("browser", "general"))
    ap.add_argument("report", type=Path)
    ap.add_argument("--model", required=True)
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--benchmarks", default=",".join(BROWSER))
    args = ap.parse_args()
    try:
        report = json.loads(args.report.read_bytes())
        if not isinstance(report, dict):
            raise ValueError("Expected a JSON report object")
        if args.kind == "browser":
            verify_browser(report, args.model, args.seed, tuple(args.benchmarks.split(",")))
        else:
            verify_general(report, args.model, args.seed)
    except (OSError, ValueError, TypeError) as exc:
        raise SystemExit(f"Invalid judge evidence: {exc}") from exc
    print(f"Verified {args.kind} result for {args.model}, seed {args.seed}: {args.report}")


if __name__ == "__main__":
    main()
