"""Preserved human-notes extraction and injection for Living Wiki Markdown files."""

from __future__ import annotations

import re

HUMAN_NOTES_START = "<!-- human-notes -->"
HUMAN_NOTES_END = "<!-- /human-notes -->"
DEFAULT_HUMAN_NOTES_PLACEHOLDER = (
    "<!-- Add your own notes below. WikiGraph preserves everything between "
    "these markers across rebuilds. -->"
)

_PAIRED_PATTERNS = (
    re.compile(
        r"<!--\s*human-notes\s*-->(.*?)<!--\s*/human-notes\s*-->",
        flags=re.DOTALL | re.IGNORECASE,
    ),
    re.compile(
        r"<!--\s*human-notes:start\s*-->(.*?)<!--\s*human-notes:end\s*-->",
        flags=re.DOTALL | re.IGNORECASE,
    ),
)
_OPEN_ONLY_PATTERN = re.compile(
    r"<!--\s*human-notes(?::start)?\s*-->(.*)$",
    flags=re.DOTALL | re.IGNORECASE,
)


def extract_human_notes(markdown_text: str) -> str | None:
    """Extract preserved user notes from an existing wiki Markdown file.

    Returns the exact inner text (stripped of only outer single framing newlines)
    if a human-notes marker is found, or ``None`` if no marker exists.
    """
    for pat in _PAIRED_PATTERNS:
        m = pat.search(markdown_text)
        if m is not None:
            return _strip_outer_framing_newlines(m.group(1))

    m = _OPEN_ONLY_PATTERN.search(markdown_text)
    if m is not None:
        return _strip_outer_framing_newlines(m.group(1))

    return None


def _strip_outer_framing_newlines(inner: str) -> str:
    """Remove at most one leading and one trailing newline introduced by marker framing."""
    text = inner.replace("\r\n", "\n")
    if text.startswith("\n"):
        text = text[1:]
    if text.endswith("\n"):
        text = text[:-1]
    return text


def has_custom_human_notes(markdown_text: str) -> bool:
    """Return True if the file contains non-empty user prose beyond the default placeholder."""
    notes = extract_human_notes(markdown_text)
    if notes is None:
        return False
    stripped = notes.strip()
    if not stripped:
        return False
    return stripped != DEFAULT_HUMAN_NOTES_PLACEHOLDER


def render_human_notes_section(existing_notes: str | None = None) -> str:
    """Render the preserved Human Notes section appended to every wiki page."""
    if existing_notes is None or existing_notes.strip() == "":
        body = DEFAULT_HUMAN_NOTES_PLACEHOLDER
    else:
        body = existing_notes
    return f"## Human Notes\n\n{HUMAN_NOTES_START}\n{body}\n{HUMAN_NOTES_END}\n"
