"""Provider-independent LLM & Embedding protocols plus offline deterministic implementations."""

from __future__ import annotations

import hashlib
import math
import re
from collections.abc import Callable
from typing import Protocol, runtime_checkable

from wikigraph.core.models import (
    CandidateClaim,
    CandidateEntity,
    CandidateObservation,
    ClaimContext,
    Entity,
    EntityMention,
    ExtractionHints,
    ExtractionResult,
    RelationDecision,
    ResolutionDecision,
    SourceChunk,
)
from wikigraph.core.registry import compact_alias_key, normalize_alias


@runtime_checkable
class LLMProvider(Protocol):
    """Provider-independent LLM interface (ARCHITECTURE.md Section 6)."""

    model_name: str

    async def extract(
        self,
        chunk: SourceChunk,
        schema_hints: ExtractionHints,
    ) -> ExtractionResult: ...

    async def disambiguate_entity(
        self,
        mention: EntityMention,
        candidates: list[Entity],
    ) -> ResolutionDecision: ...

    async def classify_relation(
        self,
        new_claim: CandidateClaim,
        existing: list[ClaimContext],
    ) -> RelationDecision: ...


@runtime_checkable
class EmbeddingProvider(Protocol):
    """Provider-independent embedding interface (ARCHITECTURE.md Section 6)."""

    dimensions: int

    async def embed(self, texts: list[str]) -> list[list[float]]: ...


# ------------------------------------------------------------------
# Deterministic Local Embedding Provider (zero external dependencies)
# ------------------------------------------------------------------

_TOKEN_RE = re.compile(r"[\w]+", flags=re.UNICODE)


class HashEmbeddingProvider:
    """Deterministic local feature-hashing embedder (character trigrams + tokens, L2-normalized).

    Used as the default offline embedder for unit tests, golden evals, and local usage
    without an external API key.
    """

    def __init__(self, dimensions: int = 128) -> None:
        self.dimensions = dimensions

    async def embed(self, texts: list[str]) -> list[list[float]]:
        return [self._embed_one(t) for t in texts]

    def _embed_one(self, text: str) -> list[float]:
        vec = [0.0] * self.dimensions
        norm = normalize_alias(text)
        if not norm:
            return vec

        tokens = _TOKEN_RE.findall(norm)
        features: list[tuple[str, float]] = []
        for tok in tokens:
            features.append((f"w:{tok}", 2.0))
            padded = f"^{tok}$"
            for i in range(max(0, len(padded) - 2)):
                features.append((f"g:{padded[i : i + 3]}", 1.0))

        for feat, weight in features:
            digest = hashlib.blake2b(feat.encode("utf-8"), digest_size=8).digest()
            idx = int.from_bytes(digest[:4], "little") % self.dimensions
            sign = 1.0 if (digest[4] & 1) == 0 else -1.0
            vec[idx] += sign * weight

        norm_val = math.sqrt(sum(v * v for v in vec))
        if norm_val > 0.0:
            vec = [v / norm_val for v in vec]
        return vec


# ------------------------------------------------------------------
# Deterministic Disambiguation Helper & Scripted/Heuristic Providers
# ------------------------------------------------------------------

# Common software engineering abbreviations used by deterministic offline disambiguation
_KNOWN_TECH_SYNONYMS: dict[str, str] = {
    "pg": "postgresql",
    "postgres": "postgresql",
    "postgresql": "postgresql",
    "mongo": "mongodb",
    "mongodb": "mongodb",
    "k8s": "kubernetes",
    "kubernetes": "kubernetes",
    "ts": "typescript",
    "typescript": "typescript",
    "js": "javascript",
    "javascript": "javascript",
    "py": "python",
    "python": "python",
    "gcp": "google cloud platform",
    "aws": "amazon web services",
    "sqlite3": "sqlite",
    "sqlite": "sqlite",
}

_ABBREV_EXPANSIONS: dict[str, str] = {
    "svc": "service",
    "auth": "authentication",
    "db": "database",
    "api": "api",
    "gw": "gateway",
    "mgr": "manager",
    "repo": "repository",
    "cfg": "config",
    "config": "configuration",
    "doc": "document",
    "docs": "documentation",
    "eng": "engineering",
    "infra": "infrastructure",
    "prod": "production",
    "stg": "staging",
    "dev": "development",
}


def _expand_tokens(name: str) -> list[str]:
    # Split camelCase before normalizing so "AuthSvc" -> ["auth", "svc"] -> ["authentication", "service"]
    spaced = re.sub(r"([a-z0-9])([A-Z])", r"\1 \2", name)
    spaced = re.sub(r"([A-Z]+)([A-Z][a-z])", r"\1 \2", spaced)
    norm = normalize_alias(spaced)
    raw_tokens = [t for t in norm.split() if t]
    return [_ABBREV_EXPANSIONS.get(t, t) for t in raw_tokens]


def deterministic_disambiguate(
    mention: EntityMention,
    candidates: list[Entity],
) -> ResolutionDecision:
    """High-precision deterministic entity disambiguator (prevents false merges)."""
    m_norm = normalize_alias(mention.name)
    m_syn = _KNOWN_TECH_SYNONYMS.get(m_norm, m_norm)
    m_expanded = _expand_tokens(mention.name)
    m_compact = compact_alias_key(mention.name)

    for cand in candidates:
        c_norm = normalize_alias(cand.canonical_name)
        c_syn = _KNOWN_TECH_SYNONYMS.get(c_norm, c_norm)
        c_expanded = _expand_tokens(cand.canonical_name)
        c_compact = compact_alias_key(cand.canonical_name)

        # 1. Known tech synonym match (e.g., PG / Postgres / PostgreSQL)
        if m_syn == c_syn:
            return ResolutionDecision(
                matched_entity_id=cand.id,
                canonical_name=cand.canonical_name,
                confidence=0.98,
                rationale=f"Known technical synonym match: '{mention.name}' == '{cand.canonical_name}'",
            )

        # 2. Expanded CamelCase / abbreviation exact match (e.g., AuthSvc == Authentication Service)
        if m_expanded and m_expanded == c_expanded:
            return ResolutionDecision(
                matched_entity_id=cand.id,
                canonical_name=cand.canonical_name,
                confidence=0.95,
                rationale=f"Abbreviation expansion match: {m_expanded}",
            )

        # 3. Exact compact match (e.g., auth-service == AuthService)
        if len(m_compact) >= 4 and m_compact == c_compact:
            return ResolutionDecision(
                matched_entity_id=cand.id,
                canonical_name=cand.canonical_name,
                confidence=0.95,
                rationale=f"Compact identifier match: '{m_compact}'",
            )

        # 4. Exact acronym of multi-word candidate (e.g., "WG" != arbitrary; require >=3 letters)
        if len(c_expanded) >= 3:
            acronym = "".join(t[0] for t in c_expanded)
            if m_compact == acronym:
                return ResolutionDecision(
                    matched_entity_id=cand.id,
                    canonical_name=cand.canonical_name,
                    confidence=0.90,
                    rationale=f"Acronym match: '{mention.name}' -> '{cand.canonical_name}'",
                )

        # 5. Reverse acronym check (e.g., mention is "Authentication Service", candidate is "AuthSvc")
        if len(m_expanded) >= 2 and m_expanded == _expand_tokens(cand.canonical_name):
            return ResolutionDecision(
                matched_entity_id=cand.id,
                canonical_name=cand.canonical_name,
                confidence=0.95,
                rationale="Reverse abbreviation match",
            )

    return ResolutionDecision(
        matched_entity_id=None,
        canonical_name=mention.name.strip(),
        confidence=0.9,
        rationale="No high-precision match among candidates; create distinct entity.",
    )


class ScriptedLLMProvider:
    """Deterministic LLMProvider for unit tests and Golden Eval suites.

    Accepts either a callable `(SourceChunk, ExtractionHints) -> ExtractionResult`
    or a dictionary mapping substring keys to `ExtractionResult`.
    """

    def __init__(
        self,
        extractor: Callable[[SourceChunk, ExtractionHints], ExtractionResult] | None = None,
        responses_by_substring: dict[str, ExtractionResult] | None = None,
        model_name: str = "scripted-eval-v1",
    ) -> None:
        self.model_name = model_name
        self._extractor = extractor
        self._responses = responses_by_substring or {}

    async def extract(
        self,
        chunk: SourceChunk,
        schema_hints: ExtractionHints,
    ) -> ExtractionResult:
        if self._extractor is not None:
            return self._extractor(chunk, schema_hints)
        for key, result in self._responses.items():
            if key in chunk.text:
                return result
        return ExtractionResult()

    async def disambiguate_entity(
        self,
        mention: EntityMention,
        candidates: list[Entity],
    ) -> ResolutionDecision:
        return deterministic_disambiguate(mention, candidates)

    async def classify_relation(
        self,
        new_claim: CandidateClaim,
        existing: list[ClaimContext],
    ) -> RelationDecision:
        return RelationDecision(
            action="COEXIST",
            rationale="Default scripted fallback; deterministic classifier takes precedence.",
        )


class HeuristicLLMProvider:
    """Offline rule-based software engineering extractor for zero-API-key CLI/local demos.

    Extracts common ADR/README/meeting-note patterns while preserving verbatim quotes and
    never inventing dates (INV-1 & INV-3).
    """

    model_name: str = "heuristic-se-v1"

    _DATE_FRAGMENT = (
        r"(?:\d{4}-\d{2}-\d{2}|(?:20\d{2}\s*[Qq][1-4]|[Qq][1-4]\s*20\d{2})"
        r"|(?:Jan(?:uary)?|Feb(?:ruary)?|Mar(?:ch)?|Apr(?:il)?|May|Jun(?:e)?|Jul(?:y)?"
        r"|Aug(?:ust)?|Sep(?:t(?:ember)?)?|Oct(?:ober)?|Nov(?:ember)?|Dec(?:ember)?"
        r"|Ocak|Şubat|Subat|Mart|Nisan|Mayıs|Mayis|Haziran|Temmuz|Ağustos|Agustos"
        r"|Eylül|Eylul|Ekim|Kasım|Kasim|Aralık|Aralik)\s+\d{4})"
    )

    async def extract(
        self,
        chunk: SourceChunk,
        schema_hints: ExtractionHints,
    ) -> ExtractionResult:
        entities: dict[str, CandidateEntity] = {}
        claims: list[CandidateClaim] = []
        observations: list[CandidateObservation] = []

        lines = [ln.strip() for ln in chunk.text.splitlines() if ln.strip()]
        for line in lines:
            if line.startswith("#"):
                continue

            # Detect speculative / observation sentences
            lower = line.lower()
            is_speculative = any(
                kw in lower
                for kw in ("maybe ", "might ", "hypothesis:", "todo:", "open question:", "considering ")
            )

            # Extract optional explicit date mentioned in the line
            date_match = re.search(self._DATE_FRAGMENT, line)
            raw_date = date_match.group(0) if date_match else None

            # Extract optional qualifier hints (env=prod / for analytics / in production)
            qualifiers: dict[str, str] = {}
            if re.search(r"\bprod(?:uction)?\b", lower):
                qualifiers["env"] = "prod"
            elif re.search(r"\bstaging\b", lower):
                qualifiers["env"] = "staging"
            if re.search(r"\banalytics\b", lower):
                qualifiers["component"] = "analytics"
            elif re.search(r"\bcore\b", lower):
                qualifiers["component"] = "core"

            # Pattern 1: "<Subject> uses/adopted/migrated to/consider <Object> as [its] primary database"
            m = re.search(
                r"([A-Z][\w\-]+(?:\s+[A-Z][\w\-]+)?)\s+(?:might\s+)?"
                r"(?:uses|adopted|switched to|migrated to|consider(?:ing)?|evaluat(?:e|ing))\s+"
                r"([A-Za-z0-9][\w\-\.]+)\s+as\s+(?:its\s+|the\s+)?primary\s+database",
                line,
            )
            if m:
                subj, obj = m.group(1).strip(), m.group(2).strip()
                self._add_ent(entities, subj, "project")
                self._add_ent(entities, obj, "technology")
                if is_speculative:
                    observations.append(
                        CandidateObservation(
                            subject=subj,
                            predicate="primary_database",
                            object_value=obj,
                            statement=line,
                            qualifiers=qualifiers,
                            raw_valid_from=raw_date,
                        )
                    )
                else:
                    claims.append(
                        CandidateClaim(
                            subject=subj,
                            predicate="primary_database",
                            object_value=obj,
                            object_is_entity=True,
                            object_entity_type="technology",
                            qualifiers=qualifiers,
                            statement=f"{subj} uses {obj} as primary database.",
                            domain_category="architecture_decision",
                            raw_valid_from=raw_date,
                            verbatim_quote=line,
                            confidence=0.88,
                        )
                    )
                continue

            # Pattern 2: "<Subject> uses library <Lib>" / "<Subject> depends on <Dep>"
            m = re.search(
                r"([A-Z][\w\-]+(?:\s+[A-Z][\w\-]+)?)\s+(uses library|depends on|supports integration with)\s+"
                r"([A-Za-z0-9][\w\-\.]+)",
                line,
            )
            if m:
                subj, verb, obj = m.group(1).strip(), m.group(2).lower(), m.group(3).strip()
                pred = (
                    "uses_library"
                    if "library" in verb
                    else ("depends_on" if "depends" in verb else "supports_integration")
                )
                self._add_ent(entities, subj, "service")
                self._add_ent(entities, obj, "technology")
                claims.append(
                    CandidateClaim(
                        subject=subj,
                        predicate=pred,
                        object_value=obj,
                        object_is_entity=True,
                        object_entity_type="technology",
                        qualifiers=qualifiers,
                        statement=f"{subj} {verb} {obj}.",
                        raw_valid_from=raw_date,
                        verbatim_quote=line,
                        confidence=0.85,
                    )
                )
                continue

            # Pattern 3: "<Subject> target release date is <Date>"
            m = re.search(
                r"([A-Z][\w\-]+(?:\s+[A-Z][\w\-]+)?)\s+target release date\s+is\s+([^.;]+)",
                line,
                flags=re.IGNORECASE,
            )
            if m:
                subj, val = m.group(1).strip(), m.group(2).strip()
                self._add_ent(entities, subj, "project")
                claims.append(
                    CandidateClaim(
                        subject=subj,
                        predicate="target_release_date",
                        object_value=val,
                        object_is_entity=False,
                        qualifiers=qualifiers,
                        statement=f"{subj} target release date is {val}.",
                        domain_category="project_schedule",
                        raw_valid_from=None,
                        verbatim_quote=line,
                        confidence=0.86,
                    )
                )

        return ExtractionResult(
            entities=list(entities.values()),
            claims=claims,
            observations=observations,
        )

    @staticmethod
    def _add_ent(bucket: dict[str, CandidateEntity], name: str, etype: str) -> None:
        key = normalize_alias(name)
        if key not in bucket:
            bucket[key] = CandidateEntity(name=name, entity_type=etype)

    async def disambiguate_entity(
        self,
        mention: EntityMention,
        candidates: list[Entity],
    ) -> ResolutionDecision:
        return deterministic_disambiguate(mention, candidates)

    async def classify_relation(
        self,
        new_claim: CandidateClaim,
        existing: list[ClaimContext],
    ) -> RelationDecision:
        return RelationDecision(
            action="COEXIST",
            rationale="Heuristic provider relies on deterministic scoped conflict classifier.",
        )
