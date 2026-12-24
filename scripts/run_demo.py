"""Run the full offline demo: outputs/ gets Excel, CSVs, metrics.json and PNG charts."""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from ledgercat.pipeline import run_demo  # noqa: E402
from ledgercat.synth import generate  # noqa: E402

if __name__ == "__main__":
    if not (ROOT / "data" / "labels.csv").exists():
        generate(ROOT / "data", seed=42)
    metrics = run_demo(ROOT / "data", ROOT / "outputs", threshold=0.6)
    print(json.dumps(metrics, indent=2, default=str))
