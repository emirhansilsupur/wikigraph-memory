"""3-Stage Entity Resolution pipeline (Exact Alias -> Hybrid FTS5/Vec -> LLM Disambiguation)."""

from __future__ import annotations

import re
from dataclasses import dataclass

from wikigraph.core.models import Entity, EntityMention
from wikigraph.core.registry import compact_alias_key, normalize_alias
from wikigraph.core.store import MemoryStore
from wikigraph.llm.base import EmbeddingProvider, LLMProvider

# Generic software domain nouns that alone MUST NOT trigger false merges
# (e.g. "Auth Service" vs "Billing Service").
_GENERIC_ENTITY_STOPWORDS = frozenset(
    {
        "service",
        "svc",
        "api",
        "app",
        "application",
        "system",
        "server",
        "client",
        "db",
        "database",
        "store",
        "engine",
        "module",
        "component",
        "project",
        "team",
        "platform",
        "layer",
        "manager",
        "gateway",
        "worker",
        "cluster",
    }
)


@dataclass(frozen=True)
class ResolvedEntity:
    entity: Entity
    created: bool
    stage: str  # "alias_exact" | "hybrid_auto" | "llm_disambiguated" | "created_new"


def _distinctive_tokens(name: str) -> set[str]:
    spaced = re.sub(r"([a-z0-9])([A-Z])", r"\1 \2", name)
    tokens = normalize_alias(spaced).split()
    return {t for t in tokens if t not in _GENERIC_ENTITY_STOPWORDS and len(t) > 1}


_NUMERONYM_RE = re.compile(r"^([a-z])(\d+)([a-z])$")


def _is_subsequence_abbrev(short: str, full: str) -> bool:
    """Return True if `short` (len >= 2) is an ordered abbreviation starting with full[0] (e.g. svc -> service)."""
    if len(short) < 2 or len(short) >= len(full) or short[0] != full[0]:
        return False
    it = iter(full)
    return all(ch in it for ch in short)


def _is_numeronym_match(short: str, full: str) -> bool:
    """Return True for standard SE numeronyms like k8s <-> kubernetes, i18n <-> internationalization."""
    m = _NUMERONYM_RE.match(short)
    if not m:
        return False
    first, count_str, last = m.group(1), m.group(2), m.group(3)
    return (
        len(full) == int(count_str) + 2
        and full[0] == first
        and full[-1] == last
    )


def _tokens_abbrev_compatible(x: str, y: str) -> bool:
    if x == y:
        return True
    shorter, longer = (x, y) if len(x) <= len(y) else (y, x)
    # Handle pluralized abbreviations like "docs" <-> "documentation"
    candidates = [shorter]
    if len(shorter) >= 4 and shorter.endswith("s"):
        candidates.append(shorter[:-1])
    for cand in candidates:
        if len(cand) >= 3 and longer.startswith(cand):
            return True
        if len(cand) >= 2 and _is_subsequence_abbrev(cand, longer):
            return True
    return False


def _lexical_similarity(a: str, b: str) -> float:
    na, nb = normalize_alias(a), normalize_alias(b)
    if not na or not nb:
        return 0.0
    if na == nb:
        return 1.0
    ca, cb = compact_alias_key(a), compact_alias_key(b)
    if len(ca) >= 4 and ca == cb:
        return 0.96

    # Check numeronym matches (e.g., k8s <-> kubernetes)
    if _is_numeronym_match(ca, cb) or _is_numeronym_match(cb, ca):
        return 0.84

    # Check acronym / prefix / consonant-abbreviation compatibility (e.g. "AuthSvc" vs "Authentication Service")
    spaced_a = re.sub(r"([a-z0-9])([A-Z])", r"\1 \2", a)
    spaced_b = re.sub(r"([a-z0-9])([A-Z])", r"\1 \2", b)
    ta = normalize_alias(spaced_a).split()
    tb = normalize_alias(spaced_b).split()

    if len(ta) == len(tb) and len(ta) >= 2:
        compat = sum(1 for x, y in zip(ta, tb, strict=True) if _tokens_abbrev_compatible(x, y))
        if compat == len(ta):
            return 0.85

    # Acronym check (e.g., "TS" / "TypeScript", "API" / multi-word)
    if len(tb) >= 2 and ca == "".join(t[0] for t in tb):
        return 0.80
    if len(ta) >= 2 and cb == "".join(t[0] for t in ta):
        return 0.80

    # Prefix or 2-letter abbreviation on single-word technical identifiers
    # (e.g., Postgres <-> PostgreSQL, Mongo <-> MongoDB, PG <-> PostgreSQL)
    if len(na.split()) == 1 and len(nb.split()) == 1:
        shorter, longer = (ca, cb) if len(ca) <= len(cb) else (cb, ca)
        if len(shorter) >= 4 and longer.startswith(shorter):
            return 0.84
        if len(shorter) == 2 and shorter[0] == longer[0] and shorter[1] in longer[1:]:
            return 0.74

    # Distinctive token Jaccard (ignoring generic words like "service" / "api")
    da = _distinctive_tokens(a)
    db = _distinctive_tokens(b)
    if not da or not db:
        return 0.0
    inter = len(da & db)
    if inter == 0:
        return 0.0
    return (inter / len(da | db)) * 0.88


class EntityResolver:
    """3-stage namespace-scoped Entity Resolution engine (ARCHITECTURE.md Section 6)."""

    def __init__(
        self,
        store: MemoryStore,
        llm: LLMProvider,
        embedder: EmbeddingProvider,
        auto_merge_threshold: float = 0.94,
        disambiguate_threshold: float = 0.68,
    ) -> None:
        self.store = store
        self.llm = llm
        self.embedder = embedder
        self.auto_merge_threshold = auto_merge_threshold
        self.disambiguate_threshold = disambiguate_threshold

    async def resolve(
        self,
        namespace_id: str,
        mention: EntityMention,
        source_version_id: str | None = None,
    ) -> ResolvedEntity:
        """Resolve an entity mention strictly inside `namespace_id`."""
        # Stage A: Exact normalized alias lookup
        exact = self.store.find_entity_by_alias(namespace_id, mention.name)
        if exact is not None:
            self._attach_aliases(namespace_id, exact.id, mention, source_version_id)
            return ResolvedEntity(entity=exact, created=False, stage="alias_exact")

        for extra_alias in mention.aliases:
            matched = self.store.find_entity_by_alias(namespace_id, extra_alias)
            if matched is not None:
                self._attach_aliases(namespace_id, matched.id, mention, source_version_id)
                return ResolvedEntity(entity=matched, created=False, stage="alias_exact")

        # Stage B: Hybrid candidate retrieval (FTS5 + embeddings + lexical/abbreviation scan)
        mention_vec = (await self.embedder.embed([mention.name]))[0]
        candidate_scores: dict[str, tuple[Entity, float]] = {}

        for ent, _ in self.store.search_entities_fts(namespace_id, mention.name, limit=8):
            sim = _lexical_similarity(mention.name, ent.canonical_name)
            candidate_scores[ent.id] = (ent, sim)

        for ent, vec_sim in self.store.search_entities_vec(namespace_id, mention_vec, limit=8):
            lex_sim = _lexical_similarity(mention.name, ent.canonical_name)
            # Combine vector and lexical signals conservatively to prevent false merges
            # (e.g. "Auth Service" vs "Billing Service" have moderate vector sim but 0 distinctive overlap)
            combined = max(lex_sim, vec_sim * 0.72 if lex_sim > 0.0 else vec_sim * 0.55)
            prev = candidate_scores.get(ent.id)
            if prev is None or combined > prev[1]:
                candidate_scores[ent.id] = (ent, combined)

        # Also check existing namespace entities for short acronyms / CamelCase abbreviations
        # that FTS5 tokenization might miss (e.g. "PG" -> "PostgreSQL", "AuthSvc" -> "Authentication Service")
        for ent in self.store.list_entities(namespace_id):
            best_lex = _lexical_similarity(mention.name, ent.canonical_name)
            for alias in self.store.get_entity_aliases(ent.id):
                best_lex = max(best_lex, _lexical_similarity(mention.name, alias))
            if best_lex >= self.disambiguate_threshold:
                prev = candidate_scores.get(ent.id)
                if prev is None or best_lex > prev[1]:
                    candidate_scores[ent.id] = (ent, best_lex)

        # Filter out incompatible entity types when both sides are specific
        ranked = [
            (ent, score)
            for ent, score in candidate_scores.values()
            if self._types_compatible(mention.entity_type, ent.entity_type)
        ]
        ranked.sort(key=lambda x: x[1], reverse=True)

        if ranked and ranked[0][1] >= self.auto_merge_threshold:
            winner = ranked[0][0]
            self._attach_aliases(namespace_id, winner.id, mention, source_version_id)
            return ResolvedEntity(entity=winner, created=False, stage="hybrid_auto")

        # Stage C: Borderline candidates -> LLM disambiguation
        borderline = [ent for ent, score in ranked[:5] if score >= self.disambiguate_threshold]
        if borderline:
            decision = await self.llm.disambiguate_entity(mention, borderline)
            valid_ids = {c.id for c in borderline}
            if decision.matched_entity_id and decision.matched_entity_id in valid_ids:
                matched_ent = next(c for c in borderline if c.id == decision.matched_entity_id)
                self._attach_aliases(namespace_id, matched_ent.id, mention, source_version_id)
                return ResolvedEntity(
                    entity=matched_ent, created=False, stage="llm_disambiguated"
                )

        # No match -> create new canonical entity and index its embedding
        created = self.store.create_entity(
            namespace_id=namespace_id,
            canonical_name=mention.name.strip(),
            entity_type=mention.entity_type,
            aliases=mention.aliases,
            source_version_id=source_version_id,
        )
        self.store.index_entity_embedding(created.id, namespace_id, mention_vec)
        return ResolvedEntity(entity=created, created=True, stage="created_new")

    def _attach_aliases(
        self,
        namespace_id: str,
        entity_id: str,
        mention: EntityMention,
        source_version_id: str | None,
    ) -> None:
        all_names = [mention.name, *mention.aliases]
        for raw in all_names:
            if normalize_alias(raw):
                self.store.add_entity_alias(
                    namespace_id=namespace_id,
                    entity_id=entity_id,
                    alias=raw,
                    alias_type="mention",
                    confidence=0.95,
                    source_version_id=source_version_id,
                )

    @staticmethod
    def _types_compatible(type_a: str, type_b: str) -> bool:
        a, b = type_a.strip().lower(), type_b.strip().lower()
        if a == b or "concept" in (a, b):
            return True
        # Software architectural groupings that extractors often interchange
        compatible_groups = (
            {"project", "service", "component", "system", "application"},
            {"technology", "library", "database", "platform", "tool", "framework"},
        )
        return any(a in grp and b in grp for grp in compatible_groups)
