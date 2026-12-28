"""Project paths shared by the native and container entry points."""

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data" / "cmapss"
MODEL_OUT = ROOT / "results" / "engine_failure_logreg.joblib"
