"""Shared labeling helpers for offline and API-backed workflows."""

from __future__ import annotations

import json
import os
from dataclasses import dataclass

try:
    from .clean_text import normalize_text
except ImportError:
    from clean_text import normalize_text

VALID_LABELS = ("analysis", "hot_take", "reaction")
DEFAULT_OPENAI_MODEL = "gpt-5"
DEFAULT_GROQ_MODEL = "llama-3.3-70b-versatile"
DEFAULT_OFFLINE_MODEL = "codex-offline-rules"

LABEL_GUIDANCE = """You are labeling r/nba comments for a discourse classification project.

Labels:
- analysis: a basketball claim supported by reasoning, stats, tactical observation, historical comparison, or specific evidence.
- hot_take: a bold or confident basketball opinion without meaningful support.
- reaction: an immediate emotional response to a game, play, trade, injury, or discussion moment with little or no argument.
"""


@dataclass(frozen=True)
class LabelDecision:
    label: str
    reason: str
    raw_response: str
    provider: str
    model: str


def build_label_prompt(text: str) -> str:
    return (
        f"{LABEL_GUIDANCE}\n"
        'Return JSON only in this exact format: {"label":"analysis|hot_take|reaction","reason":"short reason"}\n\n'
        f"Comment:\n{text}"
    )


def parse_label_response(content: str) -> tuple[str, str]:
    payload = _extract_json_object(content.strip())
    parsed = json.loads(payload)
    label = parsed.get("label", "")
    if label not in VALID_LABELS:
        raise ValueError(f"Invalid label returned: {label!r}")
    reason = str(parsed.get("reason", "")).strip()
    return label, reason


def _extract_json_object(content: str) -> str:
    if content.startswith("{") and content.endswith("}"):
        return content

    start = content.find("{")
    end = content.rfind("}")
    if start == -1 or end == -1 or end <= start:
        raise ValueError("No JSON object found in model response.")
    return content[start : end + 1]


def choose_provider() -> str:
    if os.getenv("OPENAI_API_KEY"):
        return "openai"
    if os.getenv("GROQ_API_KEY"):
        return "groq"
    return "offline"


def classify_comment(text: str, provider: str | None = None, model: str | None = None) -> LabelDecision:
    resolved_provider = provider or choose_provider()
    if resolved_provider == "offline":
        label, reason = suggest_label_heuristic(text)
        return LabelDecision(
            label=label,
            reason=reason,
            raw_response=json.dumps({"label": label, "reason": reason}),
            provider="offline",
            model=model or DEFAULT_OFFLINE_MODEL,
        )
    if resolved_provider == "openai":
        return _classify_with_openai(text, model or os.getenv("OPENAI_MODEL", DEFAULT_OPENAI_MODEL))
    if resolved_provider == "groq":
        return _classify_with_groq(text, model or os.getenv("GROQ_MODEL", DEFAULT_GROQ_MODEL))
    raise ValueError(f"Unsupported provider: {resolved_provider}")


def suggest_label_heuristic(text: str) -> tuple[str, str]:
    normalized = normalize_text(text).lower()
    words = normalized.split()
    word_count = len(words)

    reaction_signals = (
        "wtf", "no way", "unreal", "i can't believe", "i cannot believe",
        "lol", "lmao", "omg", "wow", "lets go", "let's go", "love you",
        "what the hell", "holy shit", "shout out", "lmaoo", "bruh", "sheesh",
        "😂", "💀", "🔥", "😭", "🤣", "💯",
    )
    # Only genuinely evidential phrases count as analysis signals.
    # Removed "if", "when", "while", "why", "league", "record", "class",
    # "role", "tier", "position", "gap", "system" — too generic to signal analysis.
    strong_analysis_signals = (
        # causal / reasoning connectives
        "because", "the reason", "which means", "which is why", "results in",
        "leads to", "that's why", "this is why", "due to", "therefore",
        "shows that", "proves that", "demonstrates", "indicates",
        # comparative / historical framing
        "historically", "compared to", "in comparison", "on the other hand",
        "better than his", "worse than his", "relative to",
        # quantitative evidence
        "percent", "per game", "field goal", "three point", "3-point",
        "win rate", "win percentage", "efficiency", "box score",
        "usage rate", "true shooting", "net rating", "defensive rating",
        "offensive rating", "points per possession", "turnover rate",
        "statistically", "playoff record", "according to", "numbers show",
        "on/off", "advanced stat",
    )
    tactical_signals = (
        "pick and roll", "pick-and-roll", "iso", "isolation",
        "half court", "zone defense", "man to man", "help defense", "closeout",
        "shot creation", "playmaking", "court vision", "ball movement",
        "spacing", "rotation", "scheme", "offense and", "defense and",
        "offensive system", "defensive system", "transition offense",
    )
    hot_take_signals = (
        "washed", "bust", "delusional", "softest", "overrated", "underrated",
        "trash", "pathetic", "clown", "cornball", "best to ever do it",
        "never forgive", "not worth", "will be a bust", "cancer", "bus rider",
        "is done", "is finished", "is the best player", "is the worst",
        "will never win", "will always be", "should be traded", "is washed",
        "most overrated", "most underrated", "biggest bust", "hands down the",
        "no question", "easily the best", "greatest of all time",
        "not even close", "change my mind", "unpopular opinion",
        "better than lebron", "better than jordan", "has never been",
        "will never be", "goat debate", "is a fraud", "is a joke",
        "doesn't deserve", "never deserved", "is way too", "is way overrated",
        "is way underrated", "has always been", "has never been good",
    )

    has_number = any(char.isdigit() for char in normalized)
    has_strong_analysis = any(signal in normalized for signal in strong_analysis_signals)
    has_tactical = any(signal in normalized for signal in tactical_signals)
    has_reaction_signal = any(signal in normalized for signal in reaction_signals)
    has_hot_take_signal = any(signal in normalized for signal in hot_take_signals)
    has_exclamation = "!" in text
    ends_question = text.strip().endswith("?")

    # Hot take wins if explicitly present and no hard evidence counters it.
    if has_hot_take_signal and not has_strong_analysis:
        return "hot_take", "Makes a basketball judgment without enough explicit support to count as analysis."

    # Analysis requires genuine evidence markers.
    # Numbers in a sufficiently long post are a proxy for stat-backed reasoning.
    has_stat_with_context = has_number and word_count >= 20
    if has_strong_analysis or has_tactical or has_stat_with_context:
        return "analysis", "Contains reasoning structure, supporting detail, or enough context to read as analysis."

    if (
        has_reaction_signal
        or (word_count <= 9 and (has_exclamation or ends_question))
        or (word_count <= 5 and not has_number)
    ):
        return "reaction", "Short or emotional response without sustained basketball reasoning."

    # Medium or long posts with no evidence → unsupported opinion = hot_take.
    if word_count >= 10:
        return "hot_take", "Makes a basketball judgment without enough explicit support to count as analysis."

    return "reaction", "Very short statement that reads more like a reaction than an argued claim."


def _classify_with_openai(text: str, model: str) -> LabelDecision:
    try:
        from openai import OpenAI
    except ImportError as exc:
        raise RuntimeError("The openai package is required for OPENAI_API_KEY workflows.") from exc

    client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))
    response = client.chat.completions.create(
        model=model,
        temperature=0,
        response_format={"type": "json_object"},
        messages=[{"role": "user", "content": build_label_prompt(text)}],
    )
    content = response.choices[0].message.content or "{}"
    label, reason = parse_label_response(content)
    return LabelDecision(label=label, reason=reason, raw_response=content, provider="openai", model=model)


def _classify_with_groq(text: str, model: str) -> LabelDecision:
    try:
        from groq import Groq
    except ImportError as exc:
        raise RuntimeError("The groq package is required for GROQ_API_KEY workflows.") from exc

    client = Groq(api_key=os.getenv("GROQ_API_KEY"))
    response = client.chat.completions.create(
        model=model,
        temperature=0,
        response_format={"type": "json_object"},
        messages=[{"role": "user", "content": build_label_prompt(text)}],
    )
    content = response.choices[0].message.content or "{}"
    label, reason = parse_label_response(content)
    return LabelDecision(label=label, reason=reason, raw_response=content, provider="groq", model=model)
