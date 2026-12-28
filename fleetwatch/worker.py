"""Small, explicit JSON interface between the Airflow and ML Python environments."""

import json
import sys
from pathlib import Path

from fleetwatch.workflow import compare, prepare, test_model, train_model

STEPS = {"prepare": prepare, "train": train_model, "test": test_model, "compare": compare}


if __name__ == "__main__":
    step, output = sys.argv[1:]
    result = STEPS[step](**json.load(sys.stdin))
    Path(output).write_text(json.dumps(result), encoding="utf-8")
