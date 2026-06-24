"""Run a teacher-model baseline on the locked test split."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

try:
    from .llm_labeling import VALID_LABELS, classify_comment
except ImportError:
    from llm_labeling import VALID_LABELS, classify_comment

DATA_DIR = Path(__file__).resolve().parents[1] / "data"
OUTPUT_DIR = Path(__file__).resolve().parents[1] / "outputs"


def run(
    test_path: Path,
    output_path: Path,
    provider: str | None = None,
    model: str | None = None,
) -> int:
    with test_path.open(newline="", encoding="utf-8") as infile:
        rows = list(csv.DictReader(infile))

    predictions: list[dict[str, str]] = []
    true_labels: list[str] = []
    predicted_labels: list[str] = []

    for row in rows:
        decision = classify_comment(row["text"], provider=provider, model=model)
        true_labels.append(row["label"])
        predicted_labels.append(decision.label)
        predictions.append(
            {
                "text": row["text"],
                "true_label": row["label"],
                "predicted_label": decision.label,
                "reason": decision.reason,
                "provider": decision.provider,
                "model": decision.model,
            }
        )

    payload = {
        "provider": predictions[0]["provider"] if predictions else provider,
        "model": predictions[0]["model"] if predictions else model,
        "accuracy": accuracy_score(true_labels, predicted_labels) if predictions else 0.0,
        "classification_report": classification_report(
            true_labels,
            predicted_labels,
            labels=list(VALID_LABELS),
            output_dict=True,
            zero_division=0,
        )
        if predictions
        else {},
        "confusion_matrix": confusion_matrix(
            true_labels,
            predicted_labels,
            labels=list(VALID_LABELS),
        ).tolist()
        if predictions
        else [],
        "predictions": predictions,
    }
    output_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"Wrote baseline results to {output_path}")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--test", type=Path, default=DATA_DIR / "test.csv")
    parser.add_argument("--output", type=Path, default=OUTPUT_DIR / "baseline_results.json")
    parser.add_argument("--provider", choices=("offline", "openai", "groq"), default=None)
    parser.add_argument("--model", default=None)
    args = parser.parse_args()
    return run(args.test, args.output, provider=args.provider, model=args.model)


if __name__ == "__main__":
    raise SystemExit(main())
