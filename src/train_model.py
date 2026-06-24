"""Fine-tune DistilBERT and evaluate teacher-label agreement on the test split."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
from datasets import Dataset
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    DataCollatorWithPadding,
    Trainer,
    TrainingArguments,
    pipeline,
)

LABEL_TO_ID = {"analysis": 0, "hot_take": 1, "reaction": 2}
ID_TO_LABEL = {value: key for key, value in LABEL_TO_ID.items()}
DATA_DIR = Path(__file__).resolve().parents[1] / "data"
MODEL_DIR = Path(__file__).resolve().parents[1] / "models" / "takemeter-distilbert"
OUTPUT_DIR = Path(__file__).resolve().parents[1] / "outputs"


def load_csv(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as infile:
        return list(csv.DictReader(infile))


def to_dataset(rows: list[dict[str, str]], tokenizer: AutoTokenizer) -> Dataset:
    dataset = Dataset.from_dict(
        {
            "text": [row["text"] for row in rows],
            "label": [LABEL_TO_ID[row["label"]] for row in rows],
        }
    )
    return dataset.map(lambda batch: tokenizer(batch["text"], truncation=True), batched=True)


def compute_metrics(eval_pred: tuple[np.ndarray, np.ndarray]) -> dict[str, float]:
    logits, labels = eval_pred
    predictions = np.argmax(logits, axis=-1)
    report = classification_report(
        labels,
        predictions,
        labels=list(ID_TO_LABEL.keys()),
        target_names=list(LABEL_TO_ID.keys()),
        output_dict=True,
        zero_division=0,
    )
    return {
        "accuracy": accuracy_score(labels, predictions),
        "macro_f1": report["macro avg"]["f1-score"],
    }


def save_confusion_matrix(matrix: np.ndarray, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(6, 5))
    image = ax.imshow(matrix, cmap="Blues")
    ax.set_xticks(range(len(LABEL_TO_ID)))
    ax.set_xticklabels(LABEL_TO_ID.keys(), rotation=45, ha="right")
    ax.set_yticks(range(len(LABEL_TO_ID)))
    ax.set_yticklabels(LABEL_TO_ID.keys())
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    ax.set_title("Teacher-Agreement Confusion Matrix")

    for row_index in range(matrix.shape[0]):
        for column_index in range(matrix.shape[1]):
            ax.text(column_index, row_index, str(matrix[row_index, column_index]), ha="center", va="center")

    fig.colorbar(image, ax=ax)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def run(train_path: Path, validation_path: Path, test_path: Path) -> int:
    train_rows = load_csv(train_path)
    validation_rows = load_csv(validation_path)
    test_rows = load_csv(test_path)

    tokenizer = AutoTokenizer.from_pretrained("distilbert-base-uncased")
    train_dataset = to_dataset(train_rows, tokenizer)
    validation_dataset = to_dataset(validation_rows, tokenizer)
    test_dataset = to_dataset(test_rows, tokenizer)

    model = AutoModelForSequenceClassification.from_pretrained(
        "distilbert-base-uncased",
        num_labels=len(LABEL_TO_ID),
        id2label=ID_TO_LABEL,
        label2id=LABEL_TO_ID,
    )

    # analysis is now the minority class after re-labeling; weight inversely to frequency.
    class_weights = torch.tensor([3.5, 1.0, 1.5], dtype=torch.float)

    class WeightedTrainer(Trainer):
        def compute_loss(self, model, inputs, return_outputs=False, **kwargs):
            labels = inputs.pop("labels")
            outputs = model(**inputs)
            logits = outputs.logits
            loss = torch.nn.CrossEntropyLoss(weight=class_weights.to(logits.device))(logits, labels)
            return (loss, outputs) if return_outputs else loss

    training_args = TrainingArguments(
        output_dir=str(OUTPUT_DIR / "trainer"),
        learning_rate=3e-5,
        per_device_train_batch_size=16,
        per_device_eval_batch_size=16,
        num_train_epochs=5,
        seed=42,
        eval_strategy="epoch",
        save_strategy="epoch",
        logging_strategy="epoch",
        load_best_model_at_end=True,
        metric_for_best_model="macro_f1",
        greater_is_better=True,
        report_to=[],
    )

    trainer = WeightedTrainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=validation_dataset,
        data_collator=DataCollatorWithPadding(tokenizer=tokenizer),
        compute_metrics=compute_metrics,
    )
    trainer.train()

    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    trainer.save_model(str(MODEL_DIR))
    tokenizer.save_pretrained(str(MODEL_DIR))

    predictions = trainer.predict(test_dataset)
    predicted_ids = np.argmax(predictions.predictions, axis=-1)
    predicted_labels = [ID_TO_LABEL[index] for index in predicted_ids]
    true_labels = [row["label"] for row in test_rows]

    matrix = confusion_matrix(true_labels, predicted_labels, labels=list(LABEL_TO_ID.keys()))
    report = classification_report(
        true_labels,
        predicted_labels,
        labels=list(LABEL_TO_ID.keys()),
        output_dict=True,
        zero_division=0,
    )

    classifier = pipeline(
        "text-classification",
        model=str(MODEL_DIR),
        tokenizer=str(MODEL_DIR),
        top_k=None,
    )

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    predictions_path = OUTPUT_DIR / "fine_tuned_predictions.csv"
    wrong_predictions_path = OUTPUT_DIR / "wrong_predictions.csv"
    with predictions_path.open("w", newline="", encoding="utf-8") as predictions_file, wrong_predictions_path.open(
        "w", newline="", encoding="utf-8"
    ) as wrong_file:
        fieldnames = ["text", "true_label", "predicted_label", "confidence", "probabilities"]
        predictions_writer = csv.DictWriter(predictions_file, fieldnames=fieldnames)
        wrong_writer = csv.DictWriter(wrong_file, fieldnames=fieldnames)
        predictions_writer.writeheader()
        wrong_writer.writeheader()

        for row, predicted_label in zip(test_rows, predicted_labels):
            probabilities = classifier(row["text"])[0]
            probability_map = {item["label"]: item["score"] for item in probabilities}
            payload = {
                "text": row["text"],
                "true_label": row["label"],
                "predicted_label": predicted_label,
                "confidence": probability_map[predicted_label],
                "probabilities": json.dumps(probability_map),
            }
            predictions_writer.writerow(payload)
            if row["label"] != predicted_label:
                wrong_writer.writerow(payload)

    save_confusion_matrix(matrix, OUTPUT_DIR / "confusion_matrix.png")
    results = {
        "model": "distilbert-base-uncased",
        "evaluation_target": "teacher labels",
        "hyperparameters": {"epochs": 5, "learning_rate": 3e-5, "batch_size": 16, "seed": 42, "class_weights": {"analysis": 3.5, "hot_take": 1.0, "reaction": 1.5}},
        "accuracy": accuracy_score(true_labels, predicted_labels),
        "macro_f1": report["macro avg"]["f1-score"],
        "classification_report": report,
        "confusion_matrix": matrix.tolist(),
    }
    (OUTPUT_DIR / "evaluation_results.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"Model saved to {MODEL_DIR}")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train", type=Path, default=DATA_DIR / "train.csv")
    parser.add_argument("--validation", type=Path, default=DATA_DIR / "validation.csv")
    parser.add_argument("--test", type=Path, default=DATA_DIR / "test.csv")
    args = parser.parse_args()
    return run(args.train, args.validation, args.test)


if __name__ == "__main__":
    raise SystemExit(main())
