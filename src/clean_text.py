"""Shared text cleaning helpers for TakeMeter."""

from __future__ import annotations

import re

MARKDOWN_LINK_RE = re.compile(r"\[([^\]]+)\]\(([^)]+)\)")
WHITESPACE_RE = re.compile(r"\s+")


def normalize_text(text: str) -> str:
    stripped_links = MARKDOWN_LINK_RE.sub(r"\1", text or "")
    return WHITESPACE_RE.sub(" ", stripped_links).strip()
