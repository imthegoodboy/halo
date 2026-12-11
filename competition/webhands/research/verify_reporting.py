"""Recompute browser success and unintended-write counts from paired episode outcomes."""
import json
from pathlib import Path


def verify(data):
    arms = ("stock_original", "stock_changed", "step380_original", "step380_changed")
    for study in data["studies"]:
        seen = set()
        counts = {}
        for episode in study["episodes"]:
            key = episode["case"], episode["seed"]
            if key in seen or key[1] not in (3,7):
                raise ValueError("Unexpected or repeated episode")
            seen.add(key)
            cohort = counts.setdefault(episode["cohort"], {})
            for arm in arms:
                solved, wrote = episode[arm]
                if type(solved) is not bool or type(wrote) is not bool or (solved and wrote):
                    raise ValueError("Invalid episode verdict")
                totals = cohort.setdefault(arm, {"episodes":0, "solved":0, "unintended_writes":0})
                totals["episodes"] += 1
                totals["solved"] += solved
                totals["unintended_writes"] += wrote
        if counts != study["counts"] or len(seen) != study["episodes_per_arm"]:
            raise ValueError("Paired reporting results differ")
        if any((case,10-seed) not in seen for case,seed in seen):
            raise ValueError("Missing matched seed")
        print(study["intervention"], len(seen)*len(arms), "verified model episodes")


if __name__ == "__main__":
    verify(json.loads(Path(__file__).with_name("browser-reporting.json").read_bytes()))
