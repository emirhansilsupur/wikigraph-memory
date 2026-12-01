"""Structured extraction orchestration and deterministic Verbatim Grounding Verifier (INV-1)."""

from __future__ import annotations

import re
from dataclasses import dataclass

from wikigraph.core.models import (
    CandidateClaim,
    CandidateEntity,
    CandidateObservation,
    ExtractionHints,
    SourceChunk,
)
from wikigraph.llm.base import LLMProvider
from wikigraph.pipeline.chunker import offset_to_line


@dataclass(frozen=True)
class VerifiedSpan:
    """Verified verbatim span inside the full immutable source_version raw_content."""

    char_start: int
    char_end: int
    line_start: int
    line_end: int
    excerpt: str


@dataclass(frozen=True)
class VerifiedClaimCandidate:
    claim: CandidateClaim
    span: VerifiedSpan


@dataclass
class VerifiedExtractionBatch:
    entities: list[CandidateEntity]
    verified_claims: list[VerifiedClaimCandidate]
    inferred_claims: list[CandidateClaim]
    observations: list[CandidateObservation]
    grounding_failures: list[str]


def verify_verbatim_quote(
    full_text: str,
    chunk: SourceChunk,
    quote: str,
) -> VerifiedSpan | None:
    """Deterministically verify that `quote` exists verbatim inside `chunk` (INV-1 gate).

    Never delegates verification to an LLM. Returns exact global character & line offsets
    into `full_text` with the exact substring from `full_text`, or `None` if ungrounded.
    """
    cleaned = quote.strip()
    if not cleaned:
        return None

    # 1. Exact substring match inside chunk
    idx = chunk.text.find(cleaned)
    if idx != -1:
        g_start = chunk.char_start + idx
        g_end = g_start + len(cleaned)
        return _make_span(full_text, g_start, g_end)

    # 2. Whitespace-normalized match (handles wrapped markdown lines / repeated spaces)
    tokens = cleaned.split()
    if not tokens:
        return None
    pattern = r"\s+".join(re.escape(tok) for tok in tokens)
    m = re.search(pattern, chunk.text)
    if m is not None:
        g_start = chunk.char_start + m.start()
        g_end = chunk.char_start + m.end()
        return _make_span(full_text, g_start, g_end)

    # 3. Case-insensitive whitespace-normalized match (only for non-trivial quotes >= 12 chars)
    if len(cleaned) >= 12:
        m = re.search(pattern, chunk.text, flags=re.IGNORECASE)
        if m is not None:
            g_start = chunk.char_start + m.start()
            g_end = chunk.char_start + m.end()
            return _make_span(full_text, g_start, g_end)

    return None


def _make_span(full_text: str, char_start: int, char_end: int) -> VerifiedSpan:
    excerpt = full_text[char_start:char_end]
    line_start = offset_to_line(full_text, char_start)
    line_end = offset_to_line(full_text, max(char_start, char_end - 1))
    return VerifiedSpan(
        char_start=char_start,
        char_end=char_end,
        line_start=line_start,
        line_end=line_end,
        excerpt=excerpt,
    )


def _verify_claims_against_chunk(
    full_text: str,
    chunk: SourceChunk,
    claims: list[CandidateClaim],
    *,
    verified_claims: list[VerifiedClaimCandidate],
    inferred_claims: list[CandidateClaim],
    observations: list[CandidateObservation],
    grounding_failures: list[str],
) -> None:
    """Apply the deterministic INV-1 grounding gate to candidate claims against a source chunk."""
    for cand in claims:
        if cand.kind == "inferred":
            if cand.derived_from_statements:
                inferred_claims.append(cand)
            else:
                # Inferred claim with no derivation references -> downgrade to observation (INV-1)
                grounding_failures.append(
                    f"Inferred claim lacked derivation parents: {cand.statement}"
                )
                observations.append(_downgrade_to_observation(cand))
            continue

        span = verify_verbatim_quote(full_text, chunk, cand.verbatim_quote)
        if span is None:
            # Hallucinated or unverifiable quote -> NEVER enters `claims` (INV-1)
            grounding_failures.append(
                f"Ungrounded quote rejected for '{cand.subject}.{cand.predicate}': "
                f"{cand.verbatim_quote!r}"
            )
            observations.append(_downgrade_to_observation(cand))
        else:
            verified_claims.append(VerifiedClaimCandidate(claim=cand, span=span))


def verify_pre_extracted(
    full_text: str,
    *,
    claims: list[CandidateClaim] | None = None,
    entities: list[CandidateEntity] | None = None,
    observations: list[CandidateObservation] | None = None,
) -> VerifiedExtractionBatch:
    """Deterministically verify caller-extracted claims/entities/observations without any LLM call.

    Enforces the exact same INV-1 verbatim grounding gate as `extract_and_verify_chunks`:
    every direct claim must match a verbatim substring of `full_text`, and ungrounded quotes
    are automatically downgraded to observations rather than entering the `claims` table.
    """
    full_chunk = SourceChunk(
        index=0,
        text=full_text,
        char_start=0,
        char_end=len(full_text),
        line_start=1,
        line_end=offset_to_line(full_text, max(0, len(full_text) - 1)),
    )
    out_entities = list(entities or [])
    verified_claims: list[VerifiedClaimCandidate] = []
    inferred_claims: list[CandidateClaim] = []
    out_observations = list(observations or [])
    grounding_failures: list[str] = []

    _verify_claims_against_chunk(
        full_text,
        full_chunk,
        list(claims or []),
        verified_claims=verified_claims,
        inferred_claims=inferred_claims,
        observations=out_observations,
        grounding_failures=grounding_failures,
    )

    return VerifiedExtractionBatch(
        entities=out_entities,
        verified_claims=verified_claims,
        inferred_claims=inferred_claims,
        observations=out_observations,
        grounding_failures=grounding_failures,
    )


async def extract_and_verify_chunks(
    full_text: str,
    chunks: list[SourceChunk],
    hints: ExtractionHints,
    llm: LLMProvider,
) -> VerifiedExtractionBatch:
    """Run LLM extraction across chunks and enforce the deterministic grounding gate."""
    entities: list[CandidateEntity] = []
    verified_claims: list[VerifiedClaimCandidate] = []
    inferred_claims: list[CandidateClaim] = []
    observations: list[CandidateObservation] = []
    grounding_failures: list[str] = []

    for chunk in chunks:
        result = await llm.extract(chunk, hints)
        entities.extend(result.entities)
        observations.extend(result.observations)
        _verify_claims_against_chunk(
            full_text,
            chunk,
            result.claims,
            verified_claims=verified_claims,
            inferred_claims=inferred_claims,
            observations=observations,
            grounding_failures=grounding_failures,
        )

    return VerifiedExtractionBatch(
        entities=entities,
        verified_claims=verified_claims,
        inferred_claims=inferred_claims,
        observations=observations,
        grounding_failures=grounding_failures,
    )


def _downgrade_to_observation(cand: CandidateClaim) -> CandidateObservation:
    return CandidateObservation(
        subject=cand.subject,
        predicate=cand.predicate,
        object_value=cand.object_value,
        statement=cand.statement,
        qualifiers=cand.qualifiers,
        raw_valid_from=cand.raw_valid_from,
        raw_valid_until=cand.raw_valid_until,
        confidence=min(cand.confidence, 0.4),
    )
