"""FleetWatch practice. Run the score-checking exercise with Apache Airflow.

A model has already scored 16 engines. We try two rules on those same scores.
We do not train a model, send alerts or change the running app here.
"""

import json
from pathlib import Path

BATCHES = Path(__file__).resolve().parents[1] / "data" / "batches"
CAPACITY = 4
CURRENT_CUTOFF = 0.70


def read_batch(batch: str, problem: str, attempt: int = 1) -> str:
    """Get one small file. The two fake problems are for practice."""
    if batch not in ("demo", "validation"):
        raise ValueError("Choose demo or validation.")
    if problem == "temporary" and attempt == 1:
        raise TimeoutError("Practice error. The file took too long to arrive.")
    rows = json.loads((BATCHES / f"{batch}.json").read_text(encoding="utf-8"))
    if problem == "bad_score":
        rows[0][1] = 1.5
    return json.dumps(rows)


def check_batch(raw: str) -> dict[str, float]:
    """Check for 16 different engines, each with a score from 0 to 1."""
    rows = json.loads(raw)
    if not isinstance(rows, list) or len(rows) != 16:
        raise ValueError("Expected a list of 16 engines.")
    scores = {}
    for row in rows:
        if not isinstance(row, list) or len(row) != 2:
            raise ValueError("Each row needs an engine ID and a score.")
        engine, score = row
        if not isinstance(engine, str) or not engine.strip() or engine in scores:
            raise ValueError(f"Missing or repeated engine ID: {engine!r}")
        if type(score) not in (int, float) or not 0 <= score <= 1:
            raise ValueError(f"Bad score for {engine}. Expected 0 to 1, got {score}.")
        scores[engine] = float(score)
    return scores


def flag_engines(scores: dict[str, float], cutoff: float) -> list[str]:
    """An engine goes on the list when its score reaches the cutoff."""
    if type(cutoff) not in (int, float) or not 0 <= cutoff <= 1:
        raise ValueError("The cutoff must be between 0 and 1.")
    return sorted(engine for engine, score in scores.items() if score >= cutoff)


def compare(current: list[str], proposed: list[str]) -> dict:
    """A shorter list might still miss problems. Never deploy automatically."""
    decision = "HOLD" if len(proposed) > CAPACITY else "CHECK OUTCOMES"
    print(f"Current rule flags {len(current)} engines. New rule flags {len(proposed)}.")
    print(f"The team can check {CAPACITY}. Decision = {decision}.")
    print("Newly flagged engines:", sorted(set(proposed) - set(current)))
    return {"current": len(current), "proposed": len(proposed), "decision": decision}
