"""Streamlit demo UI for TakeMeter predictions."""

from __future__ import annotations

from pathlib import Path

import streamlit as st
from transformers import pipeline

MODEL_DIR = Path(__file__).resolve().parents[1] / "models" / "takemeter-distilbert"
SAMPLES = [
    "WHAT A PERFECT ENDING",
    "Crazy that CJ probably has more value than Lillard at this point in time",
    "The people who thought Russ didn't deserve MVP this year have an IQ similar to a rock",
    "I think you don't get to the level of guys like Pop and Jordan by being reasonable about things. Without some sort of addiction or obsession with the game and winning, stuff like countless hours of film study or thousands of workouts would get incredibly tedious. It's certainly not for normal people. Makes sense that guys like this just can't turn it off when it's time to hang it up.",
    "Man shut up KD. You know exactly what you did",
]


@st.cache_resource
def load_classifier():
    if not MODEL_DIR.exists():
        raise FileNotFoundError(f"Model not found at {MODEL_DIR}")
    return pipeline("text-classification", model=str(MODEL_DIR), tokenizer=str(MODEL_DIR), top_k=None)


def main() -> None:
    st.set_page_config(page_title="TakeMeter Demo")
    st.title("TakeMeter Demo UI")
    text = st.text_area("Comment text", value=SAMPLES[0])
    sample = st.selectbox("Built-in samples", ["Custom"] + SAMPLES)
    if sample != "Custom":
        text = sample
    if st.button("Classify"):
        classifier = load_classifier()
        probabilities = classifier(text)[0]
        best = max(probabilities, key=lambda item: item["score"])
        st.subheader(f"Predicted label: {best['label']}")
        st.write(f"Confidence: {best['score']:.2f}")
        st.write(probabilities)


if __name__ == "__main__":
    main()
