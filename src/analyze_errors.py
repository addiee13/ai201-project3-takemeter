"""Summarize error patterns from wrong_predictions.csv without inventing claims."""

from __future__ import annotations

import argparse
import csv
from collections import Counter
from pathlib import Path

OUTPUT_DIR = Path(__file__).resolve().parents[1] / "outputs"


def run(input_path: Path, output_path: Path) -> int:
    with input_path.open(newline="", encoding="utf-8") as infile:
        rows = list(csv.DictReader(infile))
    confusion_pairs = Counter((row["true_label"], row["predicted_label"]) for row in rows)
    shortest = sorted(rows, key=lambda row: len(row["text"]))[:5]
    low_conf = sorted(rows, key=lambda row: float(row["confidence"]))[:5]
    high_conf = sorted(rows, key=lambda row: float(row["confidence"]), reverse=True)[:5]

    lines = ["# Error Analysis", "", "## Most Common Confusion Pair"]
    if confusion_pairs:
        pair, count = confusion_pairs.most_common(1)[0]
        lines.append(f"- `{pair[0]} -> {pair[1]}` occurred {count} times.")
    else:
        lines.append("- No wrong predictions available yet.")

    def add_examples(title: str, examples: list[dict[str, str]]) -> None:
        lines.extend(["", f"## {title}"])
        if not examples:
            lines.append("- No examples available.")
            return
        for row in examples:
            lines.append(
                f"- `{row['true_label']} -> {row['predicted_label']}` at confidence {float(row['confidence']):.2f}: {row['text']}"
            )

    add_examples("Shortest Wrong Examples", shortest)
    add_examples("Low Confidence Wrong Examples", low_conf)
    add_examples("High Confidence Wrong Examples", high_conf)
    lines.extend(
        [
            "",
            "## Human Interpretation TODO",
            "- Review whether the most common confusion pair reflects ambiguous label boundaries, inconsistent labeling, or missing examples.",
            "- Verify whether short comments are being misread because they lack context.",
            "- Confirm whether any high-confidence mistakes expose systematic overfitting.",
        ]
    )
    output_path.write_text("\n".join(lines), encoding="utf-8")
    print(f"Wrote {output_path}")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=OUTPUT_DIR / "wrong_predictions.csv")
    parser.add_argument("--output", type=Path, default=OUTPUT_DIR / "error_analysis.md")
    args = parser.parse_args()
    return run(args.input, args.output)


if __name__ == "__main__":
    raise SystemExit(main())
