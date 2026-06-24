"""Submission-readiness checklist for TakeMeter."""

from __future__ import annotations

import csv
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def check_exists(path: Path) -> tuple[bool, str]:
    return path.exists(), f"Missing {path.name}." if not path.exists() else "OK"


def main() -> int:
    checks: list[tuple[str, bool, str]] = []
    for rel in [
        "planning.md",
        "README.md",
        "data/labeled_dataset.csv",
        "data/train.csv",
        "data/validation.csv",
        "data/test.csv",
        "outputs/baseline_results.json",
        "outputs/evaluation_results.json",
        "outputs/confusion_matrix.png",
    ]:
        path = ROOT / rel
        ok, message = check_exists(path)
        checks.append((rel, ok, message))

    labeled_path = ROOT / "data/labeled_dataset.csv"
    if labeled_path.exists():
        with labeled_path.open(newline="", encoding="utf-8") as infile:
            rows = list(csv.DictReader(infile))
        distribution = Counter(row["label"] for row in rows)
        checks.append(("dataset >= 200", len(rows) >= 200, f"Found {len(rows)} labeled examples."))
        max_ratio = (max(distribution.values()) / len(rows)) if rows else 1.0
        checks.append(("no class > 70%", max_ratio <= 0.70, f"Distribution: {dict(distribution)}"))

    readme = (ROOT / "README.md").read_text(encoding="utf-8") if (ROOT / "README.md").exists() else ""
    required_strings = [
        "Community Choice",
        "Label Taxonomy",
        "Dataset Source",
        "Fine-Tuning Approach",
        "Baseline Description",
        "Evaluation Report",
        "Confusion Matrix",
        "Wrong Prediction Analysis",
        "Sample Classifications",
        "Reflection",
        "Spec Reflection",
        "AI Usage",
    ]
    for item in required_strings:
        checks.append((f"README contains {item}", item in readme, f"Search string: {item}"))

    for name, ok, detail in checks:
        status = "PASS" if ok else "FAIL"
        print(f"[{status}] {name} - {detail}")
    return 0 if all(ok for _, ok, _ in checks) else 1


if __name__ == "__main__":
    raise SystemExit(main())
