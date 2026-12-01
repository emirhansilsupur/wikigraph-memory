"""Span-preserving document chunker maintaining exact char & line offsets."""

from __future__ import annotations

import bisect
import re

from wikigraph.core.models import SourceChunk

_HEADING_RE = re.compile(r"^(#{1,6})\s+(.+?)\s*$")


def _build_line_starts(text: str) -> list[int]:
    starts = [0]
    idx = 0
    while True:
        pos = text.find("\n", idx)
        if pos == -1:
            break
        starts.append(pos + 1)
        idx = pos + 1
    return starts


def offset_to_line(text: str, char_offset: int, line_starts: list[int] | None = None) -> int:
    """Convert a 0-based character offset to a 1-based line number."""
    starts = line_starts if line_starts is not None else _build_line_starts(text)
    clamped = max(0, min(char_offset, max(0, len(text) - 1)))
    return bisect.bisect_right(starts, clamped)


def chunk_document(text: str, max_chars: int = 2000) -> list[SourceChunk]:
    """Split a Markdown/text document into span-preserving chunks.

    Guarantee: for every returned chunk, `text[chunk.char_start:chunk.char_end] == chunk.text`.
    """
    if not text or not text.strip():
        return []

    line_starts = _build_line_starts(text)
    # Identify raw section/paragraph blocks with exact (start, end, heading) spans
    blocks: list[tuple[int, int, str | None]] = []
    current_heading: str | None = None

    pos = 0
    block_start: int | None = None
    block_end: int = 0

    lines = text.splitlines(keepends=True)
    for raw_line in lines:
        line_len = len(raw_line)
        line_start = pos
        line_end = pos + line_len
        pos = line_end

        stripped = raw_line.strip()
        heading_match = _HEADING_RE.match(stripped)

        if heading_match:
            if block_start is not None:
                blocks.append((block_start, block_end, current_heading))
                block_start = None
            current_heading = heading_match.group(2).strip()
            block_start = line_start
            block_end = line_end
            continue

        if not stripped:
            if block_start is not None:
                blocks.append((block_start, block_end, current_heading))
                block_start = None
            continue

        if block_start is None:
            block_start = line_start
        block_end = line_end

    if block_start is not None:
        blocks.append((block_start, block_end, current_heading))

    # Merge adjacent blocks within the same heading up to max_chars
    chunks: list[SourceChunk] = []
    cur_start: int | None = None
    cur_end: int = 0
    cur_heading: str | None = None

    def flush() -> None:
        nonlocal cur_start, cur_end, cur_heading
        if cur_start is None:
            return
        slice_text = text[cur_start:cur_end]
        if slice_text.strip():
            ls = offset_to_line(text, cur_start, line_starts)
            le = offset_to_line(text, max(cur_start, cur_end - 1), line_starts)
            chunks.append(
                SourceChunk(
                    index=len(chunks),
                    text=slice_text,
                    char_start=cur_start,
                    char_end=cur_end,
                    line_start=ls,
                    line_end=le,
                    heading=cur_heading,
                )
            )
        cur_start = None

    for b_start, b_end, b_heading in blocks:
        # Handle oversized single block by splitting cleanly on newline/space boundaries
        if b_end - b_start > max_chars:
            flush()
            sub_start = b_start
            while sub_start < b_end:
                sub_end = min(b_end, sub_start + max_chars)
                if sub_end < b_end:
                    nl = text.rfind("\n", sub_start, sub_end)
                    if nl > sub_start:
                        sub_end = nl + 1
                cur_start, cur_end, cur_heading = sub_start, sub_end, b_heading
                flush()
                sub_start = sub_end
            continue

        if cur_start is None:
            cur_start, cur_end, cur_heading = b_start, b_end, b_heading
        elif b_heading == cur_heading and (b_end - cur_start) <= max_chars:
            cur_end = b_end
        else:
            flush()
            cur_start, cur_end, cur_heading = b_start, b_end, b_heading

    flush()
    return chunks
