"""Streamlit app for manual TakeMeter label review."""

from __future__ import annotations

import csv
from collections import Counter
from pathlib import Path

import streamlit as st

DATA_DIR = Path(__file__).resolve().parents[1] / "data"
SUGGESTED_PATH = DATA_DIR / "raw_comments_with_suggestions.csv"
RAW_PATH = DATA_DIR / "raw_comments.csv"
LABELED_PATH = DATA_DIR / "labeled_dataset.csv"
REJECTED_PATH = DATA_DIR / "rejected_comments.csv"
SKIPPED_PATH = DATA_DIR / "skipped_comments.csv"
VALID_LABELS = ("analysis", "hot_take", "reaction")
LABLED_FIELDNAMES = [
    "text",
    "label",
    "notes",
    "source_url",
    "thread_title",
    "comment_id",
]


def load_rows() -> list[dict[str, str]]:
    source = SUGGESTED_PATH if SUGGESTED_PATH.exists() else RAW_PATH
    with source.open(newline="", encoding="utf-8") as infile:
        return list(csv.DictReader(infile))


def load_existing_rows(path: Path) -> list[dict[str, str]]:
    if not path.exists():
        return []
    with path.open(newline="", encoding="utf-8") as infile:
        return list(csv.DictReader(infile))


def load_existing_ids(path: Path) -> set[str]:
    return {row.get("comment_id", "") for row in load_existing_rows(path)}


def append_row(path: Path, row: dict[str, str], fieldnames: list[str]) -> None:
    exists = path.exists()
    with path.open("a", newline="", encoding="utf-8") as outfile:
        writer = csv.DictWriter(outfile, fieldnames=fieldnames)
        if not exists:
            writer.writeheader()
        writer.writerow(row)


def get_done_ids() -> set[str]:
    return (
        load_existing_ids(LABELED_PATH)
        | load_existing_ids(REJECTED_PATH)
        | load_existing_ids(SKIPPED_PATH)
    )


def get_progress_counts() -> Counter[str]:
    counts: Counter[str] = Counter()
    for row in load_existing_rows(LABELED_PATH):
        label = row.get("label", "")
        if label in VALID_LABELS:
            counts[label] += 1
    return counts


def filter_remaining_rows(
    rows: list[dict[str, str]],
    done_ids: set[str],
    suggested_label_filter: str,
    search_text: str,
    sort_mode: str,
) -> list[dict[str, str]]:
    remaining = [row for row in rows if row.get("comment_id", "") not in done_ids]
    if suggested_label_filter == "all":
        filtered = remaining
    else:
        filtered = [
        row for row in remaining if row.get("suggested_label", "") == suggested_label_filter
        ]

    normalized_search = search_text.strip().lower()
    if normalized_search:
        filtered = [
            row
            for row in filtered
            if normalized_search in row.get("text", "").lower()
            or normalized_search in row.get("thread_title", "").lower()
        ]

    if sort_mode == "longest_first":
        filtered.sort(key=lambda row: len(row.get("text", "")), reverse=True)
    elif sort_mode == "shortest_first":
        filtered.sort(key=lambda row: len(row.get("text", "")))

    return filtered


def show_progress(progress: Counter[str], remaining_count: int) -> None:
    total_labeled = sum(progress.values())
    st.sidebar.subheader("Progress")
    st.sidebar.metric("Labeled examples", total_labeled)
    st.sidebar.metric("Remaining comments", remaining_count)

    for label in VALID_LABELS:
        count = progress.get(label, 0)
        st.sidebar.write(f"`{label}`: {count}")

    if total_labeled:
        max_ratio = max(progress.values()) / total_labeled
        if max_ratio > 0.70:
            st.sidebar.error("One class is above 70%. Rebalance before training.")
        else:
            st.sidebar.success("Current label balance is still within the 70% cap.")

    remaining_needed = max(0, 200 - total_labeled)
    if remaining_needed:
        st.sidebar.info(f"You still need {remaining_needed} human-reviewed labels.")
    else:
        st.sidebar.success("You have at least 200 reviewed labels. Run split validation next.")


def show_row(row: dict[str, str], notes_key: str) -> None:
    st.subheader(row.get("thread_title", "Untitled thread"))
    st.write(row["text"])

    meta_left, meta_right = st.columns(2)
    meta_left.write(f"Comment ID: `{row.get('comment_id', 'unknown')}`")
    meta_left.write(f"Thread type: `{row.get('thread_type', 'unknown')}`")
    meta_left.write(f"Score: `{row.get('score', 'unknown')}`")

    suggested_label = row.get("suggested_label", "")
    suggested_reason = row.get("suggested_reason", "")
    if suggested_label in VALID_LABELS:
        meta_right.write(f"Suggested label: `{suggested_label}`")
        meta_right.write(suggested_reason or "No suggestion reason provided.")
    else:
        meta_right.write("No suggested label available.")

    source_url = row.get("source_url", "")
    if source_url:
        st.markdown(f"[Open source comment]({source_url})")

    st.text_area(
        "Annotation notes",
        key=notes_key,
        help="Optional rationale for hard cases or why you skipped/rejected it.",
    )


def save_label(row: dict[str, str], label: str, notes: str) -> None:
    append_row(
        LABELED_PATH,
        {
            "text": row["text"],
            "label": label,
            "notes": notes,
            "source_url": row.get("source_url", ""),
            "thread_title": row.get("thread_title", ""),
            "comment_id": row.get("comment_id", ""),
        },
        LABLED_FIELDNAMES,
    )


def save_decision(row: dict[str, str], path: Path, reason: str, notes: str) -> None:
    append_row(
        path,
        {
            "text": row["text"],
            "reason": reason,
            "notes": notes,
            "comment_id": row.get("comment_id", ""),
        },
        ["text", "reason", "notes", "comment_id"],
    )


def main() -> None:
    st.set_page_config(page_title="TakeMeter Annotation", layout="wide")
    st.title("TakeMeter Manual Annotation")
    st.warning("Human review required. This app never auto-approves labels.")

    all_rows = load_rows()
    done_ids = get_done_ids()

    st.sidebar.subheader("Review Queue")
    suggested_label_filter = st.sidebar.selectbox(
        "Filter by suggested label",
        ["all", *VALID_LABELS],
        help="Use this to keep your reviewed dataset balanced while still checking each comment manually.",
    )
    search_text = st.sidebar.text_input(
        "Search text or thread title",
        help="Useful for finding analytical comments with words like 'because', 'defense', 'stats', or a specific thread.",
    )
    sort_mode = st.sidebar.selectbox(
        "Sort remaining queue",
        ["original", "longest_first", "shortest_first"],
        help="Longer comments are often a better place to find `analysis` examples.",
    )

    remaining = filter_remaining_rows(
        all_rows,
        done_ids,
        suggested_label_filter,
        search_text,
        sort_mode,
    )
    progress = get_progress_counts()
    show_progress(progress, len(remaining))

    if not remaining:
        st.success("No comments left in the current filter.")
        if suggested_label_filter != "all":
            st.info("Switch the filter back to `all` to continue reviewing other comments.")
        return

    row = remaining[0]
    notes_key = f"notes-{row.get('comment_id', 'unknown')}"
    show_row(row, notes_key)
    notes = st.session_state.get(notes_key, "")

    button_columns = st.columns(6)

    suggested_label = row.get("suggested_label", "")
    if suggested_label in VALID_LABELS:
        if button_columns[0].button(f"accept suggested: {suggested_label}"):
            save_label(row, suggested_label, notes)
            st.rerun()
    else:
        button_columns[0].write("No suggestion")

    if button_columns[1].button("analysis"):
        save_label(row, "analysis", notes)
        st.rerun()

    if button_columns[2].button("hot_take"):
        save_label(row, "hot_take", notes)
        st.rerun()

    if button_columns[3].button("reaction"):
        save_label(row, "reaction", notes)
        st.rerun()

    if button_columns[4].button("skip"):
        save_decision(row, SKIPPED_PATH, "skip", notes)
        st.rerun()

    if button_columns[5].button("reject"):
        save_decision(row, REJECTED_PATH, "reject", notes)
        st.rerun()


if __name__ == "__main__":
    main()
