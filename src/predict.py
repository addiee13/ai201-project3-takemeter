"""Prediction CLI for the trained TakeMeter model."""

from __future__ import annotations

import argparse
from pathlib import Path

from transformers import pipeline

MODEL_DIR = Path(__file__).resolve().parents[1] / "models" / "takemeter-distilbert"


def run(text: str) -> int:
    if not MODEL_DIR.exists():
        raise SystemExit(f"Model not found at {MODEL_DIR}. Run train_model.py first.")
    classifier = pipeline("text-classification", model=str(MODEL_DIR), tokenizer=str(MODEL_DIR), top_k=None)
    probabilities = classifier(text)[0]
    best = max(probabilities, key=lambda item: item["score"])
    print(f"label: {best['label']}")
    print(f"confidence: {best['score']:.2f}")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("text")
    args = parser.parse_args()
    return run(args.text)


if __name__ == "__main__":
    raise SystemExit(main())
