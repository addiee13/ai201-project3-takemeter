"""Create a teacher-labeled dataset for the research-variant TakeMeter workflow."""

from __future__ import annotations

import argparse
import csv
from collections import Counter
from math import floor
from pathlib import Path

try:
    from .llm_labeling import LabelDecision, VALID_LABELS, classify_comment
except ImportError:
    from llm_labeling import LabelDecision, VALID_LABELS, classify_comment

DATA_DIR = Path(__file__).resolve().parents[1] / "data"
DEFAULT_INPUT = DATA_DIR / "raw_comments.csv"
DEFAULT_TEACHER_OUTPUT = DATA_DIR / "teacher_labeled_comments.csv"
DEFAULT_DATASET_OUTPUT = DATA_DIR / "labeled_dataset.csv"


def load_rows(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as infile:
        return list(csv.DictReader(infile))


def write_rows(path: Path, rows: list[dict[str, str]], fieldnames: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as outfile:
        writer = csv.DictWriter(outfile, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def teacher_label_rows(
    rows: list[dict[str, str]],
    provider: str | None = None,
    model: str | None = None,
) -> list[dict[str, str]]:
    labeled_rows: list[dict[str, str]] = []
    for row in rows:
        decision = classify_comment(row["text"], provider=provider, model=model)
        labeled_rows.append(_merge_teacher_decision(row, decision))
    return labeled_rows


def _merge_teacher_decision(row: dict[str, str], decision: LabelDecision) -> dict[str, str]:
    return {
        **row,
        "teacher_label": decision.label,
        "teacher_reason": decision.reason,
        "label_source": f"{decision.provider}:{decision.model}",
        "teacher_provider": decision.provider,
        "teacher_model": decision.model,
        "teacher_raw_response": decision.raw_response,
    }


def build_training_dataset(
    teacher_rows: list[dict[str, str]],
    minimum_examples: int = 220,
    max_ratio: float = 0.70,
) -> list[dict[str, str]]:
    by_label: dict[str, list[dict[str, str]]] = {label: [] for label in VALID_LABELS}
    for row in teacher_rows:
        label = row["teacher_label"]
        if label in by_label:
            by_label[label].append(row)

    if sum(len(rows) for rows in by_label.values()) < minimum_examples:
        raise ValueError("Teacher-labeled pool is smaller than the minimum dataset size.")

    counts = {label: len(rows) for label, rows in by_label.items()}
    majority_label, majority_count = max(counts.items(), key=lambda item: item[1])
    other_count = sum(count for label, count in counts.items() if label != majority_label)

    if majority_count and majority_count / sum(counts.values()) > max_ratio:
        allowed_majority = floor((max_ratio / (1 - max_ratio)) * other_count)
        by_label[majority_label] = by_label[majority_label][:allowed_majority]

    selected = [
        {
            "text": row["text"],
            "label": row["teacher_label"],
            "notes": row["teacher_reason"],
            "source_url": row.get("source_url", ""),
            "thread_title": row.get("thread_title", ""),
            "comment_id": row.get("comment_id", ""),
            "label_source": row["label_source"],
            "teacher_provider": row["teacher_provider"],
            "teacher_model": row["teacher_model"],
        }
        for label in VALID_LABELS
        for row in by_label[label]
    ]

    if len(selected) < minimum_examples:
        raise ValueError(
            f"Balanced teacher-labeled dataset only has {len(selected)} rows; need at least {minimum_examples}."
        )
    return selected


def summarize_labels(rows: list[dict[str, str]], label_field: str) -> dict[str, int]:
    return dict(Counter(row[label_field] for row in rows))


def run(
    input_path: Path,
    teacher_output_path: Path,
    dataset_output_path: Path,
    provider: str | None = None,
    model: str | None = None,
    minimum_examples: int = 220,
    max_ratio: float = 0.70,
) -> int:
    raw_rows = load_rows(input_path)
    teacher_rows = teacher_label_rows(raw_rows, provider=provider, model=model)
    write_rows(
        teacher_output_path,
        teacher_rows,
        list(teacher_rows[0].keys()) if teacher_rows else [],
    )

    dataset_rows = build_training_dataset(
        teacher_rows,
        minimum_examples=minimum_examples,
        max_ratio=max_ratio,
    )
    write_rows(
        dataset_output_path,
        dataset_rows,
        list(dataset_rows[0].keys()) if dataset_rows else [],
    )

    print(f"Wrote teacher labels to {teacher_output_path}")
    print(f"Wrote research-variant dataset to {dataset_output_path}")
    print("Teacher distribution:", summarize_labels(teacher_rows, "teacher_label"))
    print("Training distribution:", summarize_labels(dataset_rows, "label"))
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT)
    parser.add_argument("--teacher-output", type=Path, default=DEFAULT_TEACHER_OUTPUT)
    parser.add_argument("--dataset-output", type=Path, default=DEFAULT_DATASET_OUTPUT)
    parser.add_argument("--provider", choices=("offline", "openai", "groq"), default=None)
    parser.add_argument("--model", default=None)
    parser.add_argument("--minimum-examples", type=int, default=220)
    parser.add_argument("--max-ratio", type=float, default=0.70)
    args = parser.parse_args()
    return run(
        args.input,
        args.teacher_output,
        args.dataset_output,
        provider=args.provider,
        model=args.model,
        minimum_examples=args.minimum_examples,
        max_ratio=args.max_ratio,
    )


if __name__ == "__main__":
    raise SystemExit(main())
