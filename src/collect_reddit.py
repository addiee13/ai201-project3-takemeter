"""Collect cleaned public r/nba comments for Sprint 2."""

from __future__ import annotations

import argparse
import csv
import re
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import Any

import requests

REDDIT_BASE = "https://www.reddit.com"
THREAD_LISTINGS = {
    "hot": "/r/nba/hot.json",
    "new": "/r/nba/new.json",
    "top_week": "/r/nba/top.json?t=week",
    "top_month": "/r/nba/top.json?t=month",
}
DEFAULT_OUTPUT = Path(__file__).resolve().parents[1] / "data" / "raw_comments.csv"
MARKDOWN_LINK_RE = re.compile(r"\[([^\]]+)\]\(([^)]+)\)")
WHITESPACE_RE = re.compile(r"\s+")
GAME_RE = re.compile(r"\bgame thread\b", re.IGNORECASE)
POST_GAME_RE = re.compile(r"\bpost[ -]?game thread\b", re.IGNORECASE)


@dataclass(frozen=True)
class CommentRecord:
    text: str
    source_url: str
    thread_title: str
    thread_id: str
    comment_id: str
    score: int
    created_utc: float
    thread_type: str


def normalize_comment_text(text: str) -> str:
    stripped_links = MARKDOWN_LINK_RE.sub(r"\1", text)
    collapsed = WHITESPACE_RE.sub(" ", stripped_links)
    return collapsed.strip()


def should_keep_comment(text: str, author: str | None) -> bool:
    normalized = normalize_comment_text(text)
    if normalized.lower() in {"[deleted]", "[removed]"}:
        return False
    if (author or "").lower() == "automoderator":
        return False
    return len(normalized) >= 15


def classify_thread_type(title: str, fallback: str | None = None) -> str:
    if POST_GAME_RE.search(title):
        return "post-game"
    if GAME_RE.search(title):
        return "game"
    return fallback or "discussion"


def dedupe_records(records: list[CommentRecord]) -> list[CommentRecord]:
    seen: set[str] = set()
    deduped: list[CommentRecord] = []
    for record in records:
        key = normalize_comment_text(record.text).lower()
        if key in seen:
            continue
        seen.add(key)
        deduped.append(record)
    return deduped


def build_comment_url(thread_id: str, comment_id: str) -> str:
    return f"{REDDIT_BASE}/comments/{thread_id}/_/{comment_id}"


def get_json_with_retries(
    session: requests.Session,
    url: str,
    *,
    params: dict[str, Any] | None = None,
    sleep_seconds: float,
    retries: int = 3,
) -> Any:
    last_error: Exception | None = None
    for attempt in range(retries):
        try:
            response = session.get(url, params=params, timeout=30)
            if response.status_code == 429:
                retry_after = float(response.headers.get("Retry-After", sleep_seconds * 2))
                time.sleep(retry_after)
                continue
            response.raise_for_status()
            time.sleep(sleep_seconds)
            return response.json()
        except (requests.RequestException, ValueError) as exc:
            last_error = exc
            if attempt == retries - 1:
                break
            time.sleep(sleep_seconds * (attempt + 1))
    raise RuntimeError(f"Failed to fetch {url}") from last_error


def fetch_threads(
    session: requests.Session,
    *,
    listing_name: str,
    listing_path: str,
    per_listing_limit: int,
    sleep_seconds: float,
) -> list[dict[str, Any]]:
    payload = get_json_with_retries(
        session,
        f"{REDDIT_BASE}{listing_path}",
        params={"limit": per_listing_limit, "raw_json": 1},
        sleep_seconds=sleep_seconds,
    )
    children = payload.get("data", {}).get("children", [])
    threads: list[dict[str, Any]] = []
    for child in children:
        data = child.get("data", {})
        thread_id = data.get("id")
        title = normalize_comment_text(data.get("title", ""))
        if not thread_id or not title:
            continue
        threads.append(
            {
                "thread_id": thread_id,
                "thread_title": title,
                "listing_name": listing_name,
                "thread_type": classify_thread_type(title, listing_name),
            }
        )
    return threads


def flatten_comment_tree(
    nodes: list[dict[str, Any]],
    *,
    thread_id: str,
    thread_title: str,
    thread_type: str,
) -> list[CommentRecord]:
    records: list[CommentRecord] = []
    stack = list(nodes)
    while stack:
        node = stack.pop()
        if node.get("kind") != "t1":
            continue
        data = node.get("data", {})
        raw_text = data.get("body", "")
        author = data.get("author")
        if should_keep_comment(raw_text, author):
            normalized = normalize_comment_text(raw_text)
            records.append(
                CommentRecord(
                    text=normalized,
                    source_url=build_comment_url(thread_id, data.get("id", "")),
                    thread_title=thread_title,
                    thread_id=thread_id,
                    comment_id=data.get("id", ""),
                    score=int(data.get("score", 0)),
                    created_utc=float(data.get("created_utc", 0.0)),
                    thread_type=thread_type,
                )
            )
        replies = data.get("replies")
        if isinstance(replies, dict):
            stack.extend(replies.get("data", {}).get("children", []))
    return records


def fetch_comments_for_thread(
    session: requests.Session,
    *,
    thread_id: str,
    thread_title: str,
    thread_type: str,
    max_comments_per_thread: int,
    sleep_seconds: float,
) -> list[CommentRecord]:
    payload = get_json_with_retries(
        session,
        f"{REDDIT_BASE}/comments/{thread_id}.json",
        params={"limit": 500, "depth": 4, "raw_json": 1, "sort": "top"},
        sleep_seconds=sleep_seconds,
    )
    if not isinstance(payload, list) or len(payload) < 2:
        return []
    comment_nodes = payload[1].get("data", {}).get("children", [])
    flattened = flatten_comment_tree(
        comment_nodes,
        thread_id=thread_id,
        thread_title=thread_title,
        thread_type=thread_type,
    )
    return flattened[:max_comments_per_thread]


def collect_comments(
    *,
    per_listing_limit: int,
    max_comments_per_thread: int,
    target_count: int,
    sleep_seconds: float,
) -> list[CommentRecord]:
    session = requests.Session()
    session.headers.update(
        {
            "User-Agent": (
                "Mozilla/5.0 (Macintosh; Intel Mac OS X 14_0) "
                "AppleWebKit/537.36 (KHTML, like Gecko) "
                "Chrome/126.0.0.0 Safari/537.36 "
                "TakeMeterProject/1.0"
            )
        }
    )

    all_threads: list[dict[str, Any]] = []
    for listing_name, listing_path in THREAD_LISTINGS.items():
        all_threads.extend(
            fetch_threads(
                session,
                listing_name=listing_name,
                listing_path=listing_path,
                per_listing_limit=per_listing_limit,
                sleep_seconds=sleep_seconds,
            )
        )

    seen_threads: set[str] = set()
    unique_threads: list[dict[str, Any]] = []
    for thread in all_threads:
        thread_id = thread["thread_id"]
        if thread_id in seen_threads:
            continue
        seen_threads.add(thread_id)
        unique_threads.append(thread)

    collected: list[CommentRecord] = []
    for thread in unique_threads:
        records = fetch_comments_for_thread(
            session,
            thread_id=thread["thread_id"],
            thread_title=thread["thread_title"],
            thread_type=thread["thread_type"],
            max_comments_per_thread=max_comments_per_thread,
            sleep_seconds=sleep_seconds,
        )
        collected.extend(records)
        collected = dedupe_records(collected)
        if len(collected) >= target_count:
            break
    return collected


def write_records(path: Path, records: list[CommentRecord]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(
        "w",
        encoding="utf-8",
        newline="",
        delete=False,
        dir=path.parent,
    ) as temp_file:
        writer = csv.DictWriter(
            temp_file,
            fieldnames=[
                "text",
                "source_url",
                "thread_title",
                "thread_id",
                "comment_id",
                "score",
                "created_utc",
                "thread_type",
            ],
        )
        writer.writeheader()
        for record in records:
            writer.writerow(asdict(record))
        temp_path = Path(temp_file.name)
    temp_path.replace(path)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--per-listing-limit", type=int, default=20)
    parser.add_argument("--max-comments-per-thread", type=int, default=30)
    parser.add_argument("--target-count", type=int, default=320)
    parser.add_argument("--sleep-seconds", type=float, default=1.0)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    records = collect_comments(
        per_listing_limit=args.per_listing_limit,
        max_comments_per_thread=args.max_comments_per_thread,
        target_count=args.target_count,
        sleep_seconds=args.sleep_seconds,
    )
    write_records(args.output, records)
    print(f"Wrote {len(records)} cleaned comments to {args.output}")


if __name__ == "__main__":
    main()
