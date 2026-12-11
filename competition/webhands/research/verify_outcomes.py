"""Check the published supplemental aggregates using the paired item outcomes."""
import json
from math import comb, isclose
from pathlib import Path


HERE = Path(__file__).resolve().parent


def require(condition, context):
    if not condition:
        raise ValueError("Outcome mismatch: " + context)


def paired_p(gains, losses):
    n = gains + losses
    tail = sum(comb(n, k) for k in range(min(gains, losses) + 1))
    return min(1.0, 2 * tail / 2**n)


def unique(rows, n, name):
    require(len(rows) == n and len({r["id"] for r in rows}) == n, name + " coverage")


def main():
    report = json.loads((HERE.parent / "evaluation-results.json").read_bytes())
    data = json.loads((HERE / "paired-outcomes.json").read_bytes())
    browser = data["checkpoint_browser"]
    unique(browser, 296, "checkpoint comparison")
    for cohort, roles in report["candidate_study"]["cohorts"].items():
        rows = [r for r in browser if r["id"].split("/")[0] == cohort]
        for role, expected in roles.items():
            require(len(rows) == expected["episodes"] and sum(r[role]["success"] for r in rows) == expected["successes"], cohort + "/" + role)
    require(sum(r["candidate"]["unintended_write"] for r in browser if r["id"].startswith("reliability/")) == 1, "candidate reliability writes")

    rows = data["offline_grpo"]
    unique(rows, 48, "offline GRPO")
    rl = report["rl_development"]
    for role, expected in rl["scores"].items():
        items = [r[role] for r in rows]
        sums = {"successes": "success", "episodes_with_off_target_write": "off_target_write",
                "exact_report_mismatches": "report_mismatch", "scored": "scored", "flags": "flags"}
        for key, field in sums.items():
            require(sum(i[field] for i in items) == expected[key], role + "/" + key)
        require(len(items) == expected["episodes"] and isclose(expected["flag_rate"], expected["flags"] / expected["scored"]), role + " coverage and flag rate")
        reward = sum(float(i["success"]) - 0.01 * i["steps"] for i in items) / len(items)
        require(isclose(expected["mean_reward"], reward), role + " reward")
    gains = sum(r["B"]["success"] and not r["A"]["success"] for r in rows)
    losses = sum(r["A"]["success"] and not r["B"]["success"] for r in rows)
    require((gains, losses) == (rl["b_gains"], rl["b_losses"]) and isclose(paired_p(gains, losses), rl["exact_paired_p"]), "RL pairing")

    retention = data["retention"]
    require(set(retention) == {"low", "medium"}, "reasoning efforts")
    for effort, answers in retention.items():
        unique(answers, 192, effort)
    require({r["id"] for r in retention["low"]} == {r["id"] for r in retention["medium"]}, "retention question IDs")
    for s in report["general_retention"]["table"]:
        rows = [r for r in retention[s["effort"]] if r["id"].split("/")[0] == s["benchmark"]]
        require(len(rows) == s["n"] == 48, "retention subset")
        for idx, role in enumerate(("stock", "step380")):
            require(sum(r[role]["correct"] for r in rows) == s[role], role + " retention")
            require(sum(r[role]["truncated"] for r in rows) == s["token_limit"][idx], role + " token limit")
        gains = sum(r["step380"]["correct"] and not r["stock"]["correct"] for r in rows)
        losses = sum(r["stock"]["correct"] and not r["step380"]["correct"] for r in rows)
        require((gains, losses) == (s["gains"], s["losses"]) and isclose(paired_p(gains, losses), s["paired_p"]), "retention pairing")

    practice = data["practice_variants"]
    unique(practice, 219, "practice episodes per model")
    for s in report["practice_variants"]["table"]:
        rows = [r for r in practice if r[s["group"]] == s["value"]]
        require(len(rows) == s["episodes_per_model"] and len({r["task"] for r in rows}) == s["tasks"], "practice variant coverage")
        for role in ("stock", "step380"):
            require(sum(r[role] for r in rows) == s[role], role + " practice variant")

    live = data["live_sites"]
    expected = report["live_sites"]
    unique(live, expected["cases"], "live sites")
    for role, sites in expected["by_site"].items():
        for site, correct in sites.items():
            rows = [r for r in live if r["id"].startswith(site + "-")]
            require(len(rows) == 10 and sum(r[role] for r in rows) == correct, role + "/" + site)
    require(sum(r["step380"] and not r["stock"] for r in live) == expected["gains"]
            and sum(r["stock"] and not r["step380"] for r in live) == expected["losses"], "live site pairing")
    print("Verified checkpoint comparison, offline GRPO, retention, practice variants and live-site aggregates.")


if __name__ == "__main__":
    main()
