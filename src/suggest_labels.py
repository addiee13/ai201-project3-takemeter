"""Generate optional label suggestions for raw comments."""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

try:
    from .llm_labeling import classify_comment, suggest_label_heuristic
except ImportError:
    from llm_labeling import classify_comment, suggest_label_heuristic

VALID_LABELS = ("analysis", "hot_take", "reaction")
DEFAULT_INPUT = Path(__file__).resolve().parents[1] / "data" / "raw_comments.csv"
DEFAULT_OUTPUT = Path(__file__).resolve().parents[1] / "data" / "raw_comments_with_suggestions.csv"

def run(
    input_path: Path,
    output_path: Path,
    provider: str | None = None,
    model: str | None = None,
) -> int:
    with input_path.open(newline="", encoding="utf-8") as infile:
        rows = list(csv.DictReader(infile))

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", newline="", encoding="utf-8") as outfile:
        fieldnames = list(rows[0].keys()) + ["suggested_label", "suggested_reason"] if rows else []
        writer = csv.DictWriter(outfile, fieldnames=fieldnames)
        if fieldnames:
            writer.writeheader()

        for row in rows:
            try:
                decision = classify_comment(row["text"], provider=provider, model=model)
                label, reason = decision.label, decision.reason
            except Exception:
                label, reason = suggest_label_heuristic(row["text"])

            row["suggested_label"] = label
            row["suggested_reason"] = reason
            writer.writerow(row)

    print(f"Suggestions written to {output_path}")
    print("Suggestions remain optional aids only.")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--provider", choices=("openai", "groq"), default=None)
    parser.add_argument("--model", default=None)
    args = parser.parse_args()
    return run(args.input, args.output, provider=args.provider, model=args.model)


if __name__ == "__main__":
    raise SystemExit(main())
