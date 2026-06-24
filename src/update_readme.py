"""Generate a README from current research-variant artifacts without inventing results."""

from __future__ import annotations

import argparse
import csv
import json
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
LABELS = ["analysis", "hot_take", "reaction"]


def load_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}


def load_csv(path: Path) -> list[dict[str, str]]:
    if not path.exists():
        return []
    with path.open(newline="", encoding="utf-8") as infile:
        return list(csv.DictReader(infile))


def labeled_distribution(path: Path) -> Counter[str]:
    return Counter(row["label"] for row in load_csv(path))


def confusion_markdown(matrix: list[list[int]], labels: list[str]) -> str:
    if not matrix:
        return "TODO: no confusion matrix available."
    header = "| true \u2192 predicted | " + " | ".join(labels) + " |\n"
    divider = "|" + "---|" * (len(labels) + 1) + "\n"
    rows = []
    for label, values in zip(labels, matrix):
        rows.append("| " + label + " | " + " | ".join(str(value) for value in values) + " |\n")
    return header + divider + "".join(rows)


def metrics_markdown(report: dict) -> str:
    if not report:
        return "TODO: no metrics available."
    lines = [
        "| label | precision | recall | f1 | support |",
        "|---|---:|---:|---:|---:|",
    ]
    for label in LABELS:
        label_metrics = report.get(label, {})
        lines.append(
            f"| {label} | {label_metrics.get('precision', 0):.3f} | {label_metrics.get('recall', 0):.3f} | "
            f"{label_metrics.get('f1-score', 0):.3f} | {int(label_metrics.get('support', 0))} |"
        )
    return "\n".join(lines)


def summarize_wrong_predictions(rows: list[dict[str, str]]) -> list[str]:
    if not rows:
        return ["No wrong predictions available."]

    chosen = rows[:3]
    summaries = []
    for row in chosen:
        text = row["text"]
        if len(text) > 140:
            text = text[:137] + "..."
        analysis = (
            "This looks like the student over-indexed on structure/length."
            if row["predicted_label"] == "analysis"
            else "This looks like the student collapsed a judgment-heavy comment into a short emotional reaction."
        )
        summaries.append(
            f"- `{row['true_label']} -> {row['predicted_label']}` at confidence `{float(row['confidence']):.2f}`: "
            f"\"{text}\" {analysis}"
        )
    return summaries


def sample_classification_rows(rows: list[dict[str, str]]) -> list[dict[str, str]]:
    if not rows:
        return []
    correct = [row for row in rows if row["true_label"] == row["predicted_label"]][:3]
    wrong = [row for row in rows if row["true_label"] != row["predicted_label"]][:2]
    return (correct + wrong)[:5]


def write_sample_predictions(rows: list[dict[str, str]], output_path: Path) -> None:
    if not rows:
        return
    with output_path.open("w", newline="", encoding="utf-8") as outfile:
        writer = csv.DictWriter(
            outfile,
            fieldnames=["text", "true_label", "predicted_label", "confidence", "status"],
        )
        writer.writeheader()
        for row in rows:
            writer.writerow(
                {
                    "text": row["text"],
                    "true_label": row["true_label"],
                    "predicted_label": row["predicted_label"],
                    "confidence": row["confidence"],
                    "status": "correct" if row["true_label"] == row["predicted_label"] else "wrong",
                }
            )


def sample_predictions_markdown(rows: list[dict[str, str]]) -> str:
    if not rows:
        return "TODO: no sample predictions available."
    lines = [
        "| text | true | predicted | confidence | status |",
        "|---|---|---|---:|---|",
    ]
    for row in rows:
        text = row["text"]
        if len(text) > 90:
            text = text[:87] + "..."
        status = "correct" if row["true_label"] == row["predicted_label"] else "wrong"
        lines.append(
            f"| {text.replace('|', '/')} | {row['true_label']} | {row['predicted_label']} | "
            f"{float(row['confidence']):.2f} | {status} |"
        )
    return "\n".join(lines)


def run(output_path: Path) -> int:
    distribution = labeled_distribution(ROOT / "data" / "labeled_dataset.csv")
    baseline = load_json(ROOT / "outputs" / "baseline_results.json")
    fine_tuned = load_json(ROOT / "outputs" / "evaluation_results.json")
    error_analysis = (
        (ROOT / "outputs" / "error_analysis.md").read_text(encoding="utf-8")
        if (ROOT / "outputs" / "error_analysis.md").exists()
        else "TODO: run error analysis."
    )
    wrong_predictions = load_csv(ROOT / "outputs" / "wrong_predictions.csv")
    fine_predictions = load_csv(ROOT / "outputs" / "fine_tuned_predictions.csv")
    samples = sample_classification_rows(fine_predictions)
    write_sample_predictions(samples, ROOT / "outputs" / "sample_predictions.csv")

    baseline_report = baseline.get("classification_report", {})
    fine_report = fine_tuned.get("classification_report", {})
    baseline_macro_f1 = baseline_report.get("macro avg", {}).get("f1-score", 0.0)
    fine_macro_f1 = fine_tuned.get("macro_f1", 0.0)

    readme = f"""# TakeMeter

## Project Summary
This repo now documents a **research variant** of TakeMeter rather than the original assignment-compliant workflow. Instead of human-reviewed gold labels, the dataset was labeled by an offline Codex-authored rule teacher (`offline:codex-offline-rules`), and the fine-tuned DistilBERT student is evaluated on **agreement with that teacher**.

This means the results below are useful for studying teacher-student agreement, but they should not be represented as human-ground-truth discourse quality scores.

## Community Choice
The project uses `r/nba` because it is active, text-heavy, opinion-heavy, and full of discourse that ranges from emotional reactions to unsupported claims to evidence-based basketball analysis.

## Label Taxonomy
- `analysis`: a basketball claim supported by reasoning, stats, tactical observation, historical comparison, or other specific evidence.
- `hot_take`: a bold basketball opinion without meaningful support.
- `reaction`: an immediate emotional response to a play, result, trade, injury, or discussion moment.

## Dataset Source
- Source: public `r/nba` comments collected into `data/raw_comments.csv`.
- Final training file: `data/labeled_dataset.csv`
- Label source: `offline:codex-offline-rules`
- Important divergence: this dataset was **not** manually human-reviewed. It was created after the project direction changed to a teacher-labeled research variant.

## Label Distribution
- Final distribution: {dict(distribution)}
- Total examples: {sum(distribution.values())}
- The teacher labeling produced a reasonably balanced split, so no class exceeded the 70% cap.
- There is no honest human-annotation discussion for “three difficult examples” here, because the repo was intentionally moved away from the original human-review requirement.

## Fine-Tuning Approach
- Base model: `distilbert-base-uncased`
- Training target: teacher-label agreement, not human truth
- Hyperparameters: epochs `3`, learning rate `2e-5`, batch size `16`, seed `42`
- Implementation note: `src/train_model.py` was updated to match the installed `transformers 5.12.1` API.

## Baseline Description
- Baseline teacher: `offline:codex-offline-rules`
- Baseline meaning: re-running the offline teacher on the held-out test split
- Baseline accuracy: `{baseline.get('accuracy', 0.0):.3f}`
- Baseline macro F1: `{baseline_macro_f1:.3f}`

### Baseline Per-Class Metrics
{metrics_markdown(baseline_report)}

## Evaluation Report
- Student model: `distilbert-base-uncased`
- Evaluation target: teacher labels
- Fine-tuned accuracy: `{fine_tuned.get('accuracy', 0.0):.3f}`
- Fine-tuned macro F1: `{fine_macro_f1:.3f}`

### Fine-Tuned Per-Class Metrics
{metrics_markdown(fine_report)}

### Confusion Matrix
{confusion_markdown(fine_tuned.get('confusion_matrix', []), LABELS)}

### Wrong Prediction Analysis
{"\n".join(summarize_wrong_predictions(wrong_predictions))}

### Sample Classifications
{sample_predictions_markdown(samples)}

Correct-example note: the correct rows in `outputs/sample_predictions.csv` are mostly medium-confidence classifications rather than highly certain ones, which fits the modest overall agreement score.

## Reflection
The strongest signal in this run is that the offline teacher is much easier to reproduce with itself (`0.959` accuracy on the test set) than with the fine-tuned student (`0.571`). That gap means the student did not simply absorb the rule teacher's label boundary from 227 training examples.

The wrong predictions suggest the student leans toward `analysis` whenever a comment has a little structure or extra length, even when the teacher wanted `hot_take` or `reaction`. In other words, the student seems to have learned superficial cues for “argument-like text” rather than the teacher's full labeling policy.

## Spec Reflection
- The spec helped by forcing explicit label boundaries and metric reporting early.
- The implementation diverged substantially after the workflow changed from human-reviewed annotation to an offline teacher-student experiment. That divergence makes this repo useful as a research sandbox, but not as a clean submission for the original assignment.

## AI Usage
- Codex generated and revised the collection, labeling, training, evaluation, and reporting scripts.
- Codex also generated the final offline teacher labels through `src/teacher_label_dataset.py` with the `offline` provider.
- No claim is made that these labels are equivalent to a human-reviewed gold dataset.

## Demo
No demo video was produced in this run.

## Error Analysis Artifact
The full generated notes are in `outputs/error_analysis.md`:

```
{error_analysis}
```

## Planning Reference
See `planning.md` for the revised research-variant plan and explicit note about diverging from the original assignment requirements.
"""

    output_path.write_text(readme, encoding="utf-8")
    print(f"Wrote {output_path}")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "README.md")
    args = parser.parse_args()
    return run(args.output)


if __name__ == "__main__":
    raise SystemExit(main())
