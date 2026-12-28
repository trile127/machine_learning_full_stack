"""FleetWatch practice exercise. Use Python 3.10 or later from the project root.

Windows PowerShell:
    python examples/replay.py
    python examples/replay.py --test
    python examples/replay.py --candidate 0.60

Ubuntu Bash:
    python3 examples/replay.py
    python3 examples/replay.py --test
    python3 examples/replay.py --candidate 0.60

This exercise compares two rules on 16 made-up scores, one per engine.
It does not train or serve a model.
"""

import argparse
import math
import unittest
from dataclasses import dataclass

CAPACITY = 4  # Hypothetical analyst capacity per 16-engine review batch
SCORES = {
    "E01": .12, "E02": .77, "E03": .21, "E04": .39,
    "E05": .86, "E06": .03, "E07": .56, "E08": .17,
    "E09": .63, "E10": .08, "E11": .94, "E12": .28,
    "E13": .32, "E14": .48, "E15": .05, "E16": .25,
}
# Available only to the evaluator after all 16 outcomes have matured.
FAILURES_WITHIN_30 = {"E02", "E05", "E07", "E11"}


@dataclass(frozen=True)
class Release:
    name: str
    threshold: float
    model_version: str = "M1"
    features: str = "F1"

    def __post_init__(self):
        if not 0 <= self.threshold <= 1:
            raise ValueError("Use a threshold between zero and one.")


def decide(scores: dict[str, float], release: Release) -> set[str]:
    """This boundary must never receive labels or remaining useful life."""
    if any(not 0 <= score <= 1 for score in scores.values()):
        raise ValueError("Invalid risk score")
    return {engine for engine, score in scores.items() if score >= release.threshold}


def quality(alerts: set[str], actual: set[str]) -> tuple[float | None, float | None]:
    """Batch precision and recall. An empty denominator means undefined."""
    hits = len(alerts & actual)
    precision = hits / len(alerts) if alerts else None
    recall = hits / len(actual) if actual else None
    return precision, recall


def percentage(value: float | None) -> str:
    return "n/a" if value is None else f"{value:.0%}"


def replay(candidate_threshold: float) -> None:
    champion = Release("R1", .70)
    candidate = Release("R2", candidate_threshold)
    print("Synthetic exercise | 16 engine snapshots | capacity = 4 reviews")
    print("\n1. Before labels arrive")
    results = {}
    for release in (champion, candidate):
        alerts = decide(SCORES, release)
        results[release] = alerts
        status = "OVER CAPACITY" if len(alerts) > CAPACITY else "within capacity"
        print(f"{release.name}  {release.model_version}/{release.features}  "
              f"cutoff {release.threshold:.2f}  {len(alerts)} reviews  {status}")
        print("   ", " ".join(sorted(alerts)) or "(none)")
    extra = results[candidate] - results[champion]
    print("Additional reviews under R2 =", ", ".join(sorted(extra)) or "none")
    if len(results[candidate]) > CAPACITY:
        print("Block promotion. If already active in the drill, restore R1.")
        assert decide(SCORES, champion) == results[champion]
        print("Replaying R1 reproduces the original review set.")
    else:
        print("Capacity check passed. Review missed events before promoting.")

    print("\n2. After the outcome window closes for the whole batch")
    for release, alerts in results.items():
        precision, recall = quality(alerts, FAILURES_WITHIN_30)
        print(f"{release.name}  precision {percentage(precision)}  "
              f"recall {percentage(recall)}  "
              f"false alerts {len(alerts - FAILURES_WITHIN_30)}  "
              f"misses {len(FAILURES_WITHIN_30 - alerts)}")
    print("\nThese are hand-built examples. Replace the scores and labels with "
          "your own held-out replay before citing results.")


class Checks(unittest.TestCase):
    def test_threshold_is_inclusive(self):
        self.assertEqual(decide({"x": .70, "y": .69}, Release("R1", .70)), {"x"})

    def test_default_incident(self):
        old = decide(SCORES, Release("R1", .70))
        new = decide(SCORES, Release("R2", .30))
        self.assertEqual((len(old), len(new)), (3, 8))
        self.assertEqual(quality(old, FAILURES_WITHIN_30), (1.0, .75))
        self.assertEqual(quality(new, FAILURES_WITHIN_30), (.5, 1.0))

    def test_no_alerts(self):
        self.assertEqual(quality(set(), {"x"}), (None, 0.0))
        self.assertEqual(quality({"x"}, set()), (0.0, None))

    def test_reject_invalid_values(self):
        for value in [math.nan, math.inf, -.01, 1.01]:
            with self.assertRaises(ValueError):
                decide({"x": value}, Release("R1", .70))
            with self.assertRaises(ValueError):
                Release("bad", value)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--candidate", type=float, default=.30)
    parser.add_argument("--test", action="store_true")
    args = parser.parse_args()
    if args.test:
        unittest.main(argv=["replay.py"], verbosity=2)
    if not 0 <= args.candidate <= 1:
        parser.error("--candidate must be in [0, 1]")
    replay(args.candidate)
