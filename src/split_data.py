"""Validate labeled data and create stratified train/validation/test splits."""

from __future__ import annotations

import argparse
import csv
from collections import Counter
from pathlib import Path

from sklearn.model_selection import train_test_split

try:
    from .clean_text import normalize_text
except ImportError:
    from clean_text import normalize_text

VALID_LABELS = {"analysis", "hot_take", "reaction"}
DEFAULT_INPUT = Path(__file__).resolve().parents[1] / "data" / "labeled_dataset.csv"
DEFAULT_OUTPUT_DIR = Path(__file__).resolve().parents[1] / "data"


class DatasetValidationError(ValueError):
    """Raised when labeled data is not ready for training."""


def validate_rows(rows: list[dict[str, str]], minimum_examples: int = 200) -> dict[str, int]:
    if len(rows) < minimum_examples:
        raise DatasetValidationError(f"Dataset needs at least {minimum_examples} examples; found {len(rows)}.")

    seen: set[str] = set()
    distribution: Counter[str] = Counter()
    for row in rows:
        text = normalize_text(row.get("text", ""))
        label = row.get("label", "")
        if not text:
            raise DatasetValidationError("Dataset contains empty text.")
        if label not in VALID_LABELS:
            raise DatasetValidationError(f"Invalid label found: {label!r}.")
        if text.lower() in seen:
            raise DatasetValidationError("Dataset contains duplicate text.")
        seen.add(text.lower())
        distribution[label] += 1

    max_ratio = max(distribution.values()) / len(rows)
    if max_ratio > 0.70:
        raise DatasetValidationError("One class exceeds 70% of the dataset.")
    return dict(distribution)


def _write_rows(path: Path, rows: list[dict[str, str]], fieldnames: list[str]) -> None:
    with path.open("w", newline="", encoding="utf-8") as outfile:
        writer = csv.DictWriter(outfile, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def run(input_path: Path, output_dir: Path) -> int:
    with input_path.open(newline="", encoding="utf-8") as infile:
        rows = list(csv.DictReader(infile))
        fieldnames = rows[0].keys() if rows else ["text", "label", "notes", "source_url", "thread_title", "comment_id"]

    distribution = validate_rows(rows)
    print("Label distribution:", distribution)

    train_rows, temp_rows = train_test_split(
        rows,
        test_size=0.30,
        random_state=42,
        stratify=[row["label"] for row in rows],
    )
    validation_rows, test_rows = train_test_split(
        temp_rows,
        test_size=0.50,
        random_state=42,
        stratify=[row["label"] for row in temp_rows],
    )

    _write_rows(output_dir / "train.csv", train_rows, list(fieldnames))
    _write_rows(output_dir / "validation.csv", validation_rows, list(fieldnames))
    _write_rows(output_dir / "test.csv", test_rows, list(fieldnames))
    print("Wrote train/validation/test splits with seed 42.")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    args = parser.parse_args()
    return run(args.input, args.output_dir)


if __name__ == "__main__":
    raise SystemExit(main())
