import csv
import sys
from pathlib import Path

DATASET_PATH = Path(__file__).resolve().parent.parent / "spatial_drawing_dataset_30k.csv"
PASS_RATE = 0.8


def main() -> int:
    if not DATASET_PATH.exists():
        print(f"Dataset not found: {DATASET_PATH}")
        return 1

    with DATASET_PATH.open(encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        rows = list(reader)

    if not rows:
        print("Dataset is empty.")
        return 1

    valid_rows = [row for row in rows if row.get("input_text") and row.get("target_text")]
    pass_rate = len(valid_rows) / len(rows)

    print(f"Evaluated {len(rows)} rows, valid={len(valid_rows)}, pass_rate={pass_rate:.2f}")

    if pass_rate < PASS_RATE:
        print(f"Evaluation failed: pass_rate {pass_rate:.2f} < {PASS_RATE}")
        return 1

    print("Evaluation passed.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
