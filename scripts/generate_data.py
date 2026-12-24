"""Generate the seeded synthetic dataset into ./data (run from the project root)."""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from ledgercat.synth import generate  # noqa: E402

if __name__ == "__main__":
    meta = generate(ROOT / "data", seed=int(sys.argv[1]) if len(sys.argv) > 1 else 42)
    print(f"{meta['files']} export files, {meta['labelled_transactions']} labelled lines, "
          f"{meta['injected_near_duplicates']} injected near-duplicates")
