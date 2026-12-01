"""Bi-temporal SQLite repository, hybrid FTS5 + sqlite-vec search, and audit store."""

from __future__ import annotations

import hashlib
import json
import math
import re
import sqlite3
import struct
from collections.abc import Iterator
from contextlib import contextmanager
from datetime import timedelta
from pathlib import Path
from typing import Any

from wikigraph.core.models import (
    ActorType,
    AliasType,
    AsOfView,
    AuthorityRule,
    Cardinality,
    Claim,
    ClaimEvent,
    ClaimEvidenceView,
    ClaimKind,
    ClaimRelation,
    ClaimStatus,
    ClaimVersion,
    ClaimView,
    Completeness,
    Conflict,
    ConflictStatus,
    ConflictType,
    ConflictView,
    DomainCategory,
    Entity,
    EntityAlias,
    EntityHistoryEntry,
    EntityHistoryResponse,
    EpistemicSignals,
    EpistemicSummary,
    EvidenceSpan,
    FuzzyTimeBound,
    Namespace,
    ObjectRefView,
    Observation,
    ObservationStatus,
    ObservationView,
    OverlapMode,
    PredicateSpec,
    QueryResponse,
    RelationType,
    ResolutionAction,
    ResolutionProposal,
    ResolutionResult,
    Severity,
    Source,
    SourceSummaryView,
    SourceType,
    SourceVersion,
    SubjectRefView,
    SupportRole,
    TemporalView,
    TraceClaimResponse,
    ValueType,
    generate_id,
)
from wikigraph.core.registry import (
    compact_alias_key,
    compute_canonical_scope_key,
    default_authority_rules,
    default_predicate_specs,
    fallback_authority_weight,
    fallback_predicate_spec,
    normalize_alias,
    normalize_predicate,
    normalize_qualifiers,
)
from wikigraph.core.temporal import (
    evaluate_temporal_match,
    format_utc,
    normalize_timestamp,
    parse_timestamp,
    utc_now,
)

try:
    import sqlite_vec
except ImportError:  # pragma: no cover
    sqlite_vec = None  # type: ignore[assignment]

_SCHEMA_PATH = Path(__file__).with_name("schema.sql")
_FTS_TOKEN_RE = re.compile(r"[\w]+", flags=re.UNICODE)


def _pack_f32(vector: list[float]) -> bytes:
    return struct.pack(f"<{len(vector)}f", *vector)


def _cosine_distance(a: list[float], b: list[float]) -> float:
    if len(a) != len(b) or not a:
        return 1.0
    dot = sum(x * y for x, y in zip(a, b, strict=True))
    na = math.sqrt(sum(x * x for x in a))
    nb = math.sqrt(sum(y * y for y in b))
    if na == 0.0 or nb == 0.0:
        return 1.0
    return max(0.0, 1.0 - (dot / (na * nb)))


def _build_fts_query(raw_query: str) -> str:
    """Convert arbitrary user text into a safe FTS5 OR-query without syntax errors."""
    tokens = _FTS_TOKEN_RE.findall(raw_query.strip())
    if not tokens:
        return ""
    deduped = list(dict.fromkeys(tokens))
    return " OR ".join(f'"{tok}"' for tok in deduped)


class MemoryStore:
    """Single Source of Truth SQLite repository enforcing INV-1 through INV-7."""

    def __init__(self, db_path: str | Path = ":memory:") -> None:
        self.db_path = str(db_path)
        if self.db_path != ":memory:":
            Path(self.db_path).parent.mkdir(parents=True, exist_ok=True)
        self.conn = sqlite3.connect(self.db_path, check_same_thread=False)
        self.conn.row_factory = sqlite3.Row
        self.conn.execute("PRAGMA foreign_keys = ON")
        self.conn.execute("PRAGMA journal_mode = WAL")
        self.conn.execute("PRAGMA busy_timeout = 5000")

        self.vec_enabled = self._load_vec_extension()
        self._vec_dim: int | None = None
        self._savepoint_depth = 0
        self._init_schema()
        self._seed_defaults()
        self._load_vec_dim_meta()

    def _load_vec_extension(self) -> bool:
        if sqlite_vec is None or not hasattr(self.conn, "enable_load_extension"):
            return False
        try:
            self.conn.enable_load_extension(True)
            sqlite_vec.load(self.conn)
            self.conn.enable_load_extension(False)
            return True
        except Exception:
            return False

    def _init_schema(self) -> None:
        ddl = _SCHEMA_PATH.read_text(encoding="utf-8")
        self.conn.executescript(ddl)
        self.conn.commit()

    def _seed_defaults(self) -> None:
        with self.transaction():
            for spec in default_predicate_specs():
                self.conn.execute(
                    """
                    INSERT OR IGNORE INTO predicate_registry (
                        id, namespace_id, predicate, cardinality, domain_category,
                        value_type, qualifier_keys_json, description, is_builtin
                    ) VALUES (?, NULL, ?, ?, ?, ?, ?, ?, 1)
                    """,
                    (
                        spec.id,
                        spec.predicate,
                        spec.cardinality,
                        spec.domain_category,
                        spec.value_type,
                        json.dumps(spec.qualifier_keys),
                        spec.description,
                    ),
                )
            for rule in default_authority_rules():
                self.conn.execute(
                    """
                    INSERT OR IGNORE INTO source_authority_rules (
                        id, namespace_id, domain_category, source_type, authority_weight
                    ) VALUES (?, NULL, ?, ?, ?)
                    """,
                    (
                        rule.id,
                        rule.domain_category,
                        rule.source_type,
                        rule.authority_weight,
                    ),
                )

    def _load_vec_dim_meta(self) -> None:
        row = self.conn.execute(
            "SELECT value FROM index_meta WHERE key = 'vec_dim'"
        ).fetchone()
        if row is not None:
            self._vec_dim = int(row["value"])

    def _ensure_vec_tables(self, dim: int) -> None:
        if not self.vec_enabled:
            return
        if self._vec_dim is None:
            self._load_vec_dim_meta()
        if self._vec_dim == dim:
            return
        if self._vec_dim is not None and self._vec_dim != dim:
            # Dimension changed (e.g., switched embedding model); drop & recreate rebuildable indexes
            self.conn.execute("DROP TABLE IF EXISTS claim_embeddings")
            self.conn.execute("DROP TABLE IF EXISTS entity_embeddings")
        self.conn.execute(
            f"""
            CREATE VIRTUAL TABLE IF NOT EXISTS claim_embeddings USING vec0(
                item_id text primary key,
                namespace_id text partition key,
                embedding float[{dim}] distance_metric=cosine
            )
            """
        )
        self.conn.execute(
            f"""
            CREATE VIRTUAL TABLE IF NOT EXISTS entity_embeddings USING vec0(
                item_id text primary key,
                namespace_id text partition key,
                embedding float[{dim}] distance_metric=cosine
            )
            """
        )
        self.conn.execute(
            "INSERT OR REPLACE INTO index_meta (key, value) VALUES ('vec_dim', ?)",
            (str(dim),),
        )
        self._vec_dim = dim

    def close(self) -> None:
        self.conn.close()

    @contextmanager
    def transaction(self) -> Iterator[None]:
        """Nested-safe ACID transaction context manager using SQLite SAVEPOINTs."""
        sp_name = f"wg_sp_{self._savepoint_depth}"
        self._savepoint_depth += 1
        self.conn.execute(f"SAVEPOINT {sp_name}")
        try:
            yield
        except Exception:
            self.conn.execute(f"ROLLBACK TO SAVEPOINT {sp_name}")
            self.conn.execute(f"RELEASE SAVEPOINT {sp_name}")
            raise
        else:
            self.conn.execute(f"RELEASE SAVEPOINT {sp_name}")
            if self._savepoint_depth == 1:
                self.conn.commit()
        finally:
            self._savepoint_depth -= 1

    # ------------------------------------------------------------------
    # Namespaces
    # ------------------------------------------------------------------

    def ensure_namespace(
        self,
        slug: str,
        name: str | None = None,
        config: dict[str, Any] | None = None,
    ) -> Namespace:
        existing = self.get_namespace(slug)
        if existing is not None:
            return existing
        ns = Namespace(
            id=generate_id("ns"),
            slug=slug,
            name=name or slug,
            config=config or {},
            created_at=utc_now(),
        )
        with self.transaction():
            self.conn.execute(
                """
                INSERT INTO namespaces (id, slug, name, config_json, created_at)
                VALUES (?, ?, ?, ?, ?)
                """,
                (ns.id, ns.slug, ns.name, json.dumps(ns.config), ns.created_at),
            )
        return ns

    def get_namespace(self, slug_or_id: str) -> Namespace | None:
        row = self.conn.execute(
            "SELECT * FROM namespaces WHERE slug = ? OR id = ?",
            (slug_or_id, slug_or_id),
        ).fetchone()
        if row is None:
            return None
        return Namespace(
            id=row["id"],
            slug=row["slug"],
            name=row["name"],
            config=json.loads(row["config_json"]),
            created_at=row["created_at"],
        )

    def list_namespaces(self) -> list[Namespace]:
        rows = self.conn.execute("SELECT * FROM namespaces ORDER BY slug").fetchall()
        return [
            Namespace(
                id=r["id"],
                slug=r["slug"],
                name=r["name"],
                config=json.loads(r["config_json"]),
                created_at=r["created_at"],
            )
            for r in rows
        ]

    # ------------------------------------------------------------------
    # Predicate Registry & Scoped Source Authority
    # ------------------------------------------------------------------

    def get_predicate_spec(
        self,
        namespace_id: str,
        predicate: str,
    ) -> tuple[PredicateSpec, bool]:
        canonical = normalize_predicate(predicate)
        row = self.conn.execute(
            """
            SELECT * FROM predicate_registry
            WHERE predicate = ? AND (namespace_id = ? OR namespace_id IS NULL)
            ORDER BY CASE WHEN namespace_id = ? THEN 0 ELSE 1 END
            LIMIT 1
            """,
            (canonical, namespace_id, namespace_id),
        ).fetchone()
        if row is None:
            return fallback_predicate_spec(canonical), False
        return (
            PredicateSpec(
                id=row["id"],
                namespace_id=row["namespace_id"],
                predicate=row["predicate"],
                cardinality=row["cardinality"],
                domain_category=row["domain_category"],
                value_type=row["value_type"],
                qualifier_keys=json.loads(row["qualifier_keys_json"]),
                description=row["description"],
                is_builtin=bool(row["is_builtin"]),
            ),
            True,
        )

    def register_predicate(
        self,
        predicate: str,
        cardinality: Cardinality,
        domain_category: DomainCategory = "general",
        value_type: ValueType = "any",
        qualifier_keys: list[str] | None = None,
        description: str = "",
        namespace_id: str | None = None,
    ) -> PredicateSpec:
        canonical = normalize_predicate(predicate)
        qkeys = [normalize_predicate(k) for k in (qualifier_keys or []) if k.strip()]
        with self.transaction():
            if namespace_id is None:
                existing = self.conn.execute(
                    "SELECT id FROM predicate_registry WHERE namespace_id IS NULL AND predicate = ?",
                    (canonical,),
                ).fetchone()
            else:
                existing = self.conn.execute(
                    "SELECT id FROM predicate_registry WHERE namespace_id = ? AND predicate = ?",
                    (namespace_id, canonical),
                ).fetchone()

            if existing is not None:
                pid = existing["id"]
                self.conn.execute(
                    """
                    UPDATE predicate_registry
                    SET cardinality = ?, domain_category = ?, value_type = ?,
                        qualifier_keys_json = ?, description = ?
                    WHERE id = ?
                    """,
                    (cardinality, domain_category, value_type, json.dumps(qkeys), description, pid),
                )
            else:
                pid = generate_id("pred")
                self.conn.execute(
                    """
                    INSERT INTO predicate_registry (
                        id, namespace_id, predicate, cardinality, domain_category,
                        value_type, qualifier_keys_json, description, is_builtin
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, 0)
                    """,
                    (
                        pid,
                        namespace_id,
                        canonical,
                        cardinality,
                        domain_category,
                        value_type,
                        json.dumps(qkeys),
                        description,
                    ),
                )
        return PredicateSpec(
            id=pid,
            namespace_id=namespace_id,
            predicate=canonical,
            cardinality=cardinality,
            domain_category=domain_category,
            value_type=value_type,
            qualifier_keys=qkeys,
            description=description,
            is_builtin=False,
        )

    def list_predicates(self, namespace_id: str | None = None) -> list[PredicateSpec]:
        if namespace_id is None:
            rows = self.conn.execute(
                "SELECT * FROM predicate_registry WHERE namespace_id IS NULL ORDER BY predicate"
            ).fetchall()
        else:
            rows = self.conn.execute(
                """
                SELECT * FROM predicate_registry
                WHERE namespace_id = ? OR namespace_id IS NULL
                ORDER BY predicate, CASE WHEN namespace_id = ? THEN 0 ELSE 1 END
                """,
                (namespace_id, namespace_id),
            ).fetchall()
        seen: set[str] = set()
        result: list[PredicateSpec] = []
        for r in rows:
            if r["predicate"] in seen:
                continue
            seen.add(r["predicate"])
            result.append(
                PredicateSpec(
                    id=r["id"],
                    namespace_id=r["namespace_id"],
                    predicate=r["predicate"],
                    cardinality=r["cardinality"],
                    domain_category=r["domain_category"],
                    value_type=r["value_type"],
                    qualifier_keys=json.loads(r["qualifier_keys_json"]),
                    description=r["description"],
                    is_builtin=bool(r["is_builtin"]),
                )
            )
        return result

    def get_authority_weight(
        self,
        namespace_id: str,
        domain_category: DomainCategory,
        source_type: SourceType,
    ) -> int:
        row = self.conn.execute(
            """
            SELECT authority_weight FROM source_authority_rules
            WHERE domain_category = ? AND source_type = ?
              AND (namespace_id = ? OR namespace_id IS NULL)
            ORDER BY CASE WHEN namespace_id = ? THEN 0 ELSE 1 END
            LIMIT 1
            """,
            (domain_category, source_type, namespace_id, namespace_id),
        ).fetchone()
        if row is not None:
            return int(row["authority_weight"])
        return fallback_authority_weight(domain_category, source_type)

    def configure_authority_rule(
        self,
        domain_category: DomainCategory,
        source_type: SourceType,
        authority_weight: int,
        namespace_id: str | None = None,
    ) -> AuthorityRule:
        with self.transaction():
            if namespace_id is None:
                existing = self.conn.execute(
                    """
                    SELECT id FROM source_authority_rules
                    WHERE namespace_id IS NULL AND domain_category = ? AND source_type = ?
                    """,
                    (domain_category, source_type),
                ).fetchone()
            else:
                existing = self.conn.execute(
                    """
                    SELECT id FROM source_authority_rules
                    WHERE namespace_id = ? AND domain_category = ? AND source_type = ?
                    """,
                    (namespace_id, domain_category, source_type),
                ).fetchone()

            if existing is not None:
                rid = existing["id"]
                self.conn.execute(
                    "UPDATE source_authority_rules SET authority_weight = ? WHERE id = ?",
                    (authority_weight, rid),
                )
            else:
                rid = generate_id("auth")
                self.conn.execute(
                    """
                    INSERT INTO source_authority_rules (
                        id, namespace_id, domain_category, source_type, authority_weight
                    ) VALUES (?, ?, ?, ?, ?)
                    """,
                    (rid, namespace_id, domain_category, source_type, authority_weight),
                )
        return AuthorityRule(
            id=rid,
            namespace_id=namespace_id,
            domain_category=domain_category,
            source_type=source_type,
            authority_weight=authority_weight,
        )

    def get_claim_effective_authority(self, claim_id: str) -> int:
        """Compute maximum scoped authority weight from all live supporting evidence spans."""
        claim_row = self.conn.execute(
            "SELECT namespace_id, domain_category, kind FROM claims WHERE id = ?",
            (claim_id,),
        ).fetchone()
        if claim_row is None:
            return 0
        ns_id = claim_row["namespace_id"]
        domain_cat: DomainCategory = claim_row["domain_category"]

        rows = self.conn.execute(
            """
            SELECT DISTINCT s.source_type
            FROM claim_evidence ce
            JOIN evidence_spans es ON es.id = ce.evidence_span_id
            JOIN source_versions sv ON sv.id = es.source_version_id
            JOIN sources s ON s.id = sv.source_id
            WHERE ce.claim_id = ?
              AND ce.support_role IN ('primary', 'corroborating', 'derived_input')
              AND es.is_redacted = 0
              AND sv.is_redacted = 0
            """,
            (claim_id,),
        ).fetchall()
        if rows:
            return max(
                self.get_authority_weight(ns_id, domain_cat, r["source_type"])
                for r in rows
            )
        # Inferred claims without direct spans inherit conservative lower bound
        if claim_row["kind"] == "inferred":
            parent_rows = self.conn.execute(
                """
                SELECT to_claim_id FROM claim_relations
                WHERE from_claim_id = ? AND relation_type = 'DERIVED_FROM'
                """,
                (claim_id,),
            ).fetchall()
            if parent_rows:
                parent_weights = [
                    self.get_claim_effective_authority(r["to_claim_id"]) for r in parent_rows
                ]
                return min(min(parent_weights), 50)
        return 25

    # ------------------------------------------------------------------
    # Sources, Source Versions, Evidence Spans
    # ------------------------------------------------------------------

    def get_or_create_source(
        self,
        namespace_id: str,
        uri: str,
        title: str,
        source_type: SourceType,
        domain_category: DomainCategory = "general",
        writer_agent_id: str | None = None,
        created_at: str | None = None,
    ) -> Source:
        row = self.conn.execute(
            "SELECT * FROM sources WHERE namespace_id = ? AND uri = ?",
            (namespace_id, uri),
        ).fetchone()
        if row is not None:
            return self._row_to_source(row)
        src = Source(
            id=generate_id("src"),
            namespace_id=namespace_id,
            uri=uri,
            title=title,
            source_type=source_type,
            domain_category=domain_category,
            writer_agent_id=writer_agent_id,
            status="active",
            created_at=normalize_timestamp(created_at) or utc_now(),
        )
        with self.transaction():
            self.conn.execute(
                """
                INSERT INTO sources (
                    id, namespace_id, uri, title, source_type, domain_category,
                    writer_agent_id, status, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    src.id,
                    src.namespace_id,
                    src.uri,
                    src.title,
                    src.source_type,
                    src.domain_category,
                    src.writer_agent_id,
                    src.status,
                    src.created_at,
                ),
            )
        return src

    def create_source_version(
        self,
        source_id: str,
        raw_content: str,
        source_created_at: str | None = None,
        metadata: dict[str, Any] | None = None,
        recorded_at: str | None = None,
    ) -> tuple[SourceVersion, bool]:
        """Create a new immutable source_version or return existing version on duplicate content_hash."""
        content_hash = hashlib.sha256(raw_content.encode("utf-8")).hexdigest()
        existing = self.conn.execute(
            "SELECT * FROM source_versions WHERE source_id = ? AND content_hash = ?",
            (source_id, content_hash),
        ).fetchone()
        if existing is not None:
            return self._row_to_source_version(existing), True

        max_row = self.conn.execute(
            "SELECT COALESCE(MAX(version_no), 0) AS max_v FROM source_versions WHERE source_id = ?",
            (source_id,),
        ).fetchone()
        version_no = int(max_row["max_v"]) + 1
        sv = SourceVersion(
            id=generate_id("sv"),
            source_id=source_id,
            version_no=version_no,
            content_hash=content_hash,
            raw_content=raw_content,
            metadata=metadata or {},
            source_created_at=normalize_timestamp(source_created_at),
            recorded_at=normalize_timestamp(recorded_at) or utc_now(),
            is_redacted=False,
        )
        with self.transaction():
            self.conn.execute(
                """
                INSERT INTO source_versions (
                    id, source_id, version_no, content_hash, raw_content,
                    metadata_json, source_created_at, recorded_at, is_redacted
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, 0)
                """,
                (
                    sv.id,
                    sv.source_id,
                    sv.version_no,
                    sv.content_hash,
                    sv.raw_content,
                    json.dumps(sv.metadata),
                    sv.source_created_at,
                    sv.recorded_at,
                ),
            )
        return sv, False

    def get_source_version(self, source_version_id: str) -> SourceVersion | None:
        row = self.conn.execute(
            "SELECT * FROM source_versions WHERE id = ?",
            (source_version_id,),
        ).fetchone()
        return self._row_to_source_version(row) if row is not None else None

    def create_evidence_span(
        self,
        source_version_id: str,
        char_start: int,
        char_end: int,
        excerpt: str,
        line_start: int | None = None,
        line_end: int | None = None,
        recorded_at: str | None = None,
    ) -> EvidenceSpan:
        if char_end < char_start:
            raise ValueError("char_end must be >= char_start")
        span = EvidenceSpan(
            id=generate_id("ev"),
            source_version_id=source_version_id,
            char_start=char_start,
            char_end=char_end,
            line_start=line_start,
            line_end=line_end,
            excerpt=excerpt,
            excerpt_hash=hashlib.sha256(excerpt.encode("utf-8")).hexdigest(),
            is_redacted=False,
            recorded_at=normalize_timestamp(recorded_at) or utc_now(),
        )
        with self.transaction():
            self.conn.execute(
                """
                INSERT INTO evidence_spans (
                    id, source_version_id, char_start, char_end, line_start, line_end,
                    excerpt, excerpt_hash, is_redacted, recorded_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, 0, ?)
                """,
                (
                    span.id,
                    span.source_version_id,
                    span.char_start,
                    span.char_end,
                    span.line_start,
                    span.line_end,
                    span.excerpt,
                    span.excerpt_hash,
                    span.recorded_at,
                ),
            )
        return span

    # ------------------------------------------------------------------
    # Entities & Aliases
    # ------------------------------------------------------------------

    def create_entity(
        self,
        namespace_id: str,
        canonical_name: str,
        entity_type: str = "concept",
        description: str = "",
        aliases: list[str] | None = None,
        source_version_id: str | None = None,
        created_at: str | None = None,
    ) -> Entity:
        ts = normalize_timestamp(created_at) or utc_now()
        entity = Entity(
            id=generate_id("ent"),
            namespace_id=namespace_id,
            canonical_name=canonical_name.strip(),
            entity_type=entity_type.strip() or "concept",
            description=description.strip(),
            merged_into_entity_id=None,
            created_at=ts,
            updated_at=ts,
        )
        with self.transaction():
            self.conn.execute(
                """
                INSERT INTO entities (
                    id, namespace_id, canonical_name, entity_type, description,
                    merged_into_entity_id, created_at, updated_at
                ) VALUES (?, ?, ?, ?, ?, NULL, ?, ?)
                """,
                (
                    entity.id,
                    entity.namespace_id,
                    entity.canonical_name,
                    entity.entity_type,
                    entity.description,
                    entity.created_at,
                    entity.updated_at,
                ),
            )
            self.add_entity_alias(
                namespace_id=namespace_id,
                entity_id=entity.id,
                alias=entity.canonical_name,
                alias_type="exact",
                confidence=1.0,
                source_version_id=source_version_id,
            )
            for alias in aliases or []:
                if alias.strip():
                    self.add_entity_alias(
                        namespace_id=namespace_id,
                        entity_id=entity.id,
                        alias=alias.strip(),
                        alias_type="mention",
                        confidence=0.95,
                        source_version_id=source_version_id,
                    )
            self._sync_entity_fts(entity.id)
        return entity

    def get_entity(self, entity_id: str) -> Entity | None:
        visited: set[str] = set()
        current_id = entity_id
        while current_id not in visited:
            visited.add(current_id)
            row = self.conn.execute(
                "SELECT * FROM entities WHERE id = ?", (current_id,)
            ).fetchone()
            if row is None:
                return None
            if row["merged_into_entity_id"] is None:
                return self._row_to_entity(row)
            current_id = row["merged_into_entity_id"]
        return None

    def list_entities(self, namespace_id: str) -> list[Entity]:
        rows = self.conn.execute(
            """
            SELECT * FROM entities
            WHERE namespace_id = ? AND merged_into_entity_id IS NULL
            ORDER BY canonical_name
            """,
            (namespace_id,),
        ).fetchall()
        return [self._row_to_entity(r) for r in rows]

    def get_entity_aliases(self, entity_id: str) -> list[str]:
        rows = self.conn.execute(
            "SELECT alias FROM entity_aliases WHERE entity_id = ? ORDER BY alias",
            (entity_id,),
        ).fetchall()
        return [str(r["alias"]) for r in rows]

    def add_entity_alias(
        self,
        namespace_id: str,
        entity_id: str,
        alias: str,
        alias_type: AliasType = "mention",
        confidence: float = 1.0,
        source_version_id: str | None = None,
    ) -> EntityAlias:
        norm = normalize_alias(alias)
        if not norm:
            raise ValueError("Alias cannot be empty after normalization")
        existing = self.conn.execute(
            """
            SELECT * FROM entity_aliases
            WHERE namespace_id = ? AND entity_id = ? AND normalized_alias = ?
            """,
            (namespace_id, entity_id, norm),
        ).fetchone()
        if existing is not None:
            return EntityAlias(
                id=existing["id"],
                namespace_id=existing["namespace_id"],
                entity_id=existing["entity_id"],
                alias=existing["alias"],
                normalized_alias=existing["normalized_alias"],
                alias_type=existing["alias_type"],
                confidence=float(existing["confidence"]),
                source_version_id=existing["source_version_id"],
            )
        ea = EntityAlias(
            id=generate_id("als"),
            namespace_id=namespace_id,
            entity_id=entity_id,
            alias=alias.strip(),
            normalized_alias=norm,
            alias_type=alias_type,
            confidence=confidence,
            source_version_id=source_version_id,
        )
        with self.transaction():
            self.conn.execute(
                """
                INSERT INTO entity_aliases (
                    id, namespace_id, entity_id, alias, normalized_alias,
                    alias_type, confidence, source_version_id
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    ea.id,
                    ea.namespace_id,
                    ea.entity_id,
                    ea.alias,
                    ea.normalized_alias,
                    ea.alias_type,
                    ea.confidence,
                    ea.source_version_id,
                ),
            )
            self._sync_entity_fts(entity_id)
        return ea

    def find_entity_by_alias(self, namespace_id: str, name: str) -> Entity | None:
        norm = normalize_alias(name)
        if not norm:
            return None
        row = self.conn.execute(
            """
            SELECT e.*
            FROM entity_aliases ea
            JOIN entities e ON e.id = ea.entity_id
            WHERE ea.namespace_id = ? AND ea.normalized_alias = ?
            ORDER BY ea.confidence DESC
            LIMIT 1
            """,
            (namespace_id, norm),
        ).fetchone()
        if row is not None:
            return self.get_entity(row["id"])

        # Secondary deterministic exact compact match (e.g., "AuthService" == "auth-service")
        compact = compact_alias_key(name)
        if len(compact) >= 4:
            rows = self.conn.execute(
                """
                SELECT DISTINCT e.id, ea.normalized_alias
                FROM entity_aliases ea
                JOIN entities e ON e.id = ea.entity_id
                WHERE ea.namespace_id = ? AND e.merged_into_entity_id IS NULL
                """,
                (namespace_id,),
            ).fetchall()
            matches = {
                r["id"]
                for r in rows
                if r["normalized_alias"].replace(" ", "") == compact
            }
            if len(matches) == 1:
                return self.get_entity(next(iter(matches)))
        return None

    def _sync_entity_fts(self, entity_id: str) -> None:
        self.conn.execute("DELETE FROM entities_fts WHERE entity_id = ?", (entity_id,))
        row = self.conn.execute(
            "SELECT * FROM entities WHERE id = ? AND merged_into_entity_id IS NULL",
            (entity_id,),
        ).fetchone()
        if row is None:
            return
        aliases = self.get_entity_aliases(entity_id)
        self.conn.execute(
            """
            INSERT INTO entities_fts (entity_id, namespace_id, canonical_name, aliases, description)
            VALUES (?, ?, ?, ?, ?)
            """,
            (
                row["id"],
                row["namespace_id"],
                row["canonical_name"],
                " ".join(aliases),
                row["description"],
            ),
        )

    def search_entities_fts(
        self,
        namespace_id: str,
        query: str,
        limit: int = 10,
    ) -> list[tuple[Entity, float]]:
        fts_q = _build_fts_query(query)
        if not fts_q:
            return []
        rows = self.conn.execute(
            """
            SELECT entity_id, bm25(entities_fts) AS rank
            FROM entities_fts
            WHERE entities_fts MATCH ? AND namespace_id = ?
            ORDER BY rank
            LIMIT ?
            """,
            (fts_q, namespace_id, limit),
        ).fetchall()
        results: list[tuple[Entity, float]] = []
        for r in rows:
            ent = self.get_entity(r["entity_id"])
            if ent is not None:
                # Convert BM25 (more negative = better) to positive score in (0, 1]
                score = 1.0 / (1.0 + max(0.0, -float(r["rank"])))
                results.append((ent, 1.0 - score + 0.5))
        return results

    def index_entity_embedding(
        self,
        entity_id: str,
        namespace_id: str,
        vector: list[float],
    ) -> None:
        if not vector:
            return
        with self.transaction():
            if self.vec_enabled:
                self._ensure_vec_tables(len(vector))
                self.conn.execute(
                    "DELETE FROM entity_embeddings WHERE item_id = ?", (entity_id,)
                )
                self.conn.execute(
                    """
                    INSERT INTO entity_embeddings (item_id, namespace_id, embedding)
                    VALUES (?, ?, ?)
                    """,
                    (entity_id, namespace_id, _pack_f32(vector)),
                )
            else:
                self.conn.execute(
                    """
                    INSERT OR REPLACE INTO entity_embeddings_fallback
                        (entity_id, namespace_id, vector_json)
                    VALUES (?, ?, ?)
                    """,
                    (entity_id, namespace_id, json.dumps(vector)),
                )

    def search_entities_vec(
        self,
        namespace_id: str,
        vector: list[float],
        limit: int = 10,
    ) -> list[tuple[Entity, float]]:
        if not vector:
            return []
        if self.vec_enabled and self._vec_dim is None:
            self._load_vec_dim_meta()
        scored: list[tuple[str, float]] = []
        if self.vec_enabled and self._vec_dim == len(vector):
            rows = self.conn.execute(
                """
                SELECT item_id, distance
                FROM entity_embeddings
                WHERE embedding MATCH ? AND namespace_id = ? AND k = ?
                """,
                (_pack_f32(vector), namespace_id, limit),
            ).fetchall()
            scored = [(r["item_id"], max(0.0, 1.0 - float(r["distance"]))) for r in rows]
        else:
            rows = self.conn.execute(
                "SELECT entity_id, vector_json FROM entity_embeddings_fallback WHERE namespace_id = ?",
                (namespace_id,),
            ).fetchall()
            tmp: list[tuple[str, float]] = []
            for r in rows:
                sim = 1.0 - _cosine_distance(vector, json.loads(r["vector_json"]))
                tmp.append((r["entity_id"], sim))
            tmp.sort(key=lambda x: x[1], reverse=True)
            scored = tmp[:limit]

        results: list[tuple[Entity, float]] = []
        for eid, sim in scored:
            ent = self.get_entity(eid)
            if ent is not None:
                results.append((ent, sim))
        return results

    # ------------------------------------------------------------------
    # Observations (Unverified Staging Layer — INV-1)
    # ------------------------------------------------------------------

    def create_observation(
        self,
        namespace_id: str,
        subject_text: str,
        predicate: str,
        object_text: str,
        statement: str,
        qualifiers: dict[str, str] | None = None,
        temporal: dict[str, Any] | None = None,
        source_version_id: str | None = None,
        writer_agent_id: str | None = None,
        subject_entity_id: str | None = None,
        confidence: float = 0.5,
        recorded_at: str | None = None,
    ) -> Observation:
        obs = Observation(
            id=generate_id("obs"),
            namespace_id=namespace_id,
            source_version_id=source_version_id,
            writer_agent_id=writer_agent_id,
            subject_text=subject_text.strip(),
            subject_entity_id=subject_entity_id,
            predicate=normalize_predicate(predicate),
            object_text=object_text.strip(),
            statement=statement.strip(),
            qualifiers=normalize_qualifiers(qualifiers),
            temporal=temporal or {},
            status="pending",
            promoted_claim_id=None,
            confidence=confidence,
            recorded_at=normalize_timestamp(recorded_at) or utc_now(),
        )
        with self.transaction():
            self.conn.execute(
                """
                INSERT INTO observations (
                    id, namespace_id, source_version_id, writer_agent_id,
                    subject_text, subject_entity_id, predicate, object_text,
                    statement, qualifiers_json, temporal_json, status,
                    promoted_claim_id, confidence, recorded_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, NULL, ?, ?)
                """,
                (
                    obs.id,
                    obs.namespace_id,
                    obs.source_version_id,
                    obs.writer_agent_id,
                    obs.subject_text,
                    obs.subject_entity_id,
                    obs.predicate,
                    obs.object_text,
                    obs.statement,
                    json.dumps(obs.qualifiers),
                    json.dumps(obs.temporal),
                    obs.status,
                    obs.confidence,
                    obs.recorded_at,
                ),
            )
        return obs

    def list_observations(
        self,
        namespace_id: str,
        status: ObservationStatus | None = "pending",
        query_text: str | None = None,
        subject_entity_id: str | None = None,
        limit: int = 50,
    ) -> list[Observation]:
        sql = "SELECT * FROM observations WHERE namespace_id = ?"
        params: list[Any] = [namespace_id]
        if status is not None:
            sql += " AND status = ?"
            params.append(status)
        if subject_entity_id is not None:
            sql += " AND subject_entity_id = ?"
            params.append(subject_entity_id)
        sql += " ORDER BY recorded_at DESC LIMIT ?"
        params.append(limit * 3 if query_text else limit)

        rows = self.conn.execute(sql, params).fetchall()
        obs_list = [self._row_to_observation(r) for r in rows]
        if query_text:
            tokens = [t.lower() for t in _FTS_TOKEN_RE.findall(query_text)]
            if tokens:
                obs_list = [
                    o
                    for o in obs_list
                    if any(
                        tok in f"{o.subject_text} {o.predicate} {o.object_text} {o.statement}".lower()
                        for tok in tokens
                    )
                ]
        return obs_list[:limit]

    def mark_observation_status(
        self,
        observation_id: str,
        status: ObservationStatus,
        promoted_claim_id: str | None = None,
    ) -> None:
        with self.transaction():
            self.conn.execute(
                "UPDATE observations SET status = ?, promoted_claim_id = ? WHERE id = ?",
                (status, promoted_claim_id, observation_id),
            )

    # ------------------------------------------------------------------
    # Claims, Bi-Temporal Versions, Evidence, Relations, Audit Events
    # ------------------------------------------------------------------

    def create_claim(
        self,
        namespace_id: str,
        kind: ClaimKind,
        subject_entity_id: str,
        predicate: str,
        statement: str,
        object_entity_id: str | None = None,
        object_literal: str | None = None,
        qualifiers: dict[str, str] | None = None,
        domain_category: DomainCategory = "general",
        status: ClaimStatus = "active",
        confidence: float = 0.9,
        valid_from: FuzzyTimeBound | None = None,
        valid_until: FuzzyTimeBound | None = None,
        observed_at: str | None = None,
        evidence_span_ids: list[str] | None = None,
        derived_from_claim_ids: list[str] | None = None,
        extractor_model: str = "deterministic",
        actor_type: ActorType = "system",
        actor_id: str = "system",
        source_version_id: str | None = None,
        system_time: str | None = None,
    ) -> tuple[Claim, ClaimVersion]:
        """Create a grounded claim with initial bi-temporal ClaimVersion (enforces INV-1 & INV-2)."""
        ev_ids = list(evidence_span_ids or [])
        derived_ids = list(derived_from_claim_ids or [])

        # INV-1: Provenance Mandate
        if kind == "direct" and not ev_ids:
            raise ValueError(
                "INV-1 violation: direct claim requires at least one verified evidence_span_id"
            )
        if kind == "inferred" and not derived_ids and not ev_ids:
            raise ValueError(
                "INV-1 violation: inferred claim requires DERIVED_FROM claims or derived_input evidence"
            )

        ts = normalize_timestamp(system_time) or utc_now()
        canonical_pred = normalize_predicate(predicate)
        canonical_quals = normalize_qualifiers(qualifiers)
        scope_key = compute_canonical_scope_key(
            namespace_id, subject_entity_id, canonical_pred, canonical_quals
        )
        vf = valid_from or FuzzyTimeBound()
        vu = valid_until or FuzzyTimeBound()
        obs_ts = normalize_timestamp(observed_at)

        claim = Claim(
            id=generate_id("clm"),
            namespace_id=namespace_id,
            kind=kind,
            subject_entity_id=subject_entity_id,
            predicate=canonical_pred,
            object_entity_id=object_entity_id,
            object_literal=object_literal,
            qualifiers=canonical_quals,
            canonical_scope_key=scope_key,
            statement=statement.strip(),
            domain_category=domain_category,
            created_at=ts,
        )

        event = ClaimEvent(
            id=generate_id("cev"),
            namespace_id=namespace_id,
            claim_id=claim.id,
            event_type="CREATED",
            actor_type=actor_type,
            actor_id=actor_id,
            source_version_id=source_version_id,
            payload={"kind": kind, "status": status, "evidence_count": len(ev_ids)},
            recorded_at=ts,
        )

        version = ClaimVersion(
            id=generate_id("cver"),
            claim_id=claim.id,
            version_no=1,
            status=status,
            confidence=confidence,
            valid_from=vf,
            valid_until=vu,
            observed_at=obs_ts,
            system_from=ts,
            system_until=None,
            change_event_id=event.id,
        )

        with self.transaction():
            self.conn.execute(
                """
                INSERT INTO claims (
                    id, namespace_id, kind, subject_entity_id, predicate,
                    object_entity_id, object_literal, qualifiers_json,
                    canonical_scope_key, statement, domain_category, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    claim.id,
                    claim.namespace_id,
                    claim.kind,
                    claim.subject_entity_id,
                    claim.predicate,
                    claim.object_entity_id,
                    claim.object_literal,
                    json.dumps(claim.qualifiers),
                    claim.canonical_scope_key,
                    claim.statement,
                    claim.domain_category,
                    claim.created_at,
                ),
            )
            self._insert_event(event)
            self._insert_claim_version(version)

            support_role: SupportRole = "primary" if kind == "direct" else "derived_input"
            for span_id in ev_ids:
                self.conn.execute(
                    """
                    INSERT OR IGNORE INTO claim_evidence (
                        id, claim_id, evidence_span_id, support_role,
                        extraction_confidence, extractor_model, recorded_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        generate_id("ce"),
                        claim.id,
                        span_id,
                        support_role,
                        confidence,
                        extractor_model,
                        ts,
                    ),
                )

            for parent_id in derived_ids:
                self.add_claim_relation(
                    namespace_id=namespace_id,
                    from_claim_id=claim.id,
                    to_claim_id=parent_id,
                    relation_type="DERIVED_FROM",
                    rationale="Inferred from grounded parent claim",
                    recorded_by=actor_id,
                    recorded_at=ts,
                )

            if status not in ("retracted", "tombstoned"):
                self._sync_claim_fts(claim.id)

        return claim, version

    def transition_claim_version(
        self,
        claim_id: str,
        new_status: ClaimStatus,
        event_type: str,
        actor_type: ActorType = "system",
        actor_id: str = "system",
        confidence: float | None = None,
        valid_from: FuzzyTimeBound | None = None,
        valid_until: FuzzyTimeBound | None = None,
        observed_at: str | None = None,
        source_version_id: str | None = None,
        payload: dict[str, Any] | None = None,
        system_time: str | None = None,
    ) -> ClaimVersion:
        """Close current ClaimVersion (system_until=T) and append new version (INV-2)."""
        claim_row = self.conn.execute(
            "SELECT namespace_id FROM claims WHERE id = ?", (claim_id,)
        ).fetchone()
        if claim_row is None:
            raise KeyError(f"Claim not found: {claim_id}")
        ns_id = claim_row["namespace_id"]

        cur_row = self.conn.execute(
            "SELECT * FROM claim_versions WHERE claim_id = ? AND system_until IS NULL",
            (claim_id,),
        ).fetchone()
        if cur_row is None:
            raise RuntimeError(f"Claim {claim_id} has no open current version")
        current = self._row_to_claim_version(cur_row)

        ts = normalize_timestamp(system_time) or utc_now()
        if ts <= current.system_from:
            # Ensure strictly monotonic non-overlapping system time intervals
            dt = parse_timestamp(current.system_from) + timedelta(microseconds=1)
            ts = format_utc(dt)

        event = ClaimEvent(
            id=generate_id("cev"),
            namespace_id=ns_id,
            claim_id=claim_id,
            event_type=event_type,
            actor_type=actor_type,
            actor_id=actor_id,
            source_version_id=source_version_id,
            payload=payload or {"from_status": current.status, "to_status": new_status},
            recorded_at=ts,
        )

        new_version = ClaimVersion(
            id=generate_id("cver"),
            claim_id=claim_id,
            version_no=current.version_no + 1,
            status=new_status,
            confidence=current.confidence if confidence is None else confidence,
            valid_from=current.valid_from if valid_from is None else valid_from,
            valid_until=current.valid_until if valid_until is None else valid_until,
            observed_at=current.observed_at
            if observed_at is None
            else normalize_timestamp(observed_at),
            system_from=ts,
            system_until=None,
            change_event_id=event.id,
        )

        with self.transaction():
            self.conn.execute(
                "UPDATE claim_versions SET system_until = ? WHERE id = ?",
                (ts, current.id),
            )
            self._insert_event(event)
            self._insert_claim_version(new_version)
            if new_status in ("retracted", "tombstoned"):
                self.remove_claim_from_indexes(claim_id)
            else:
                self._sync_claim_fts(claim_id)

        return new_version

    def add_claim_evidence(
        self,
        claim_id: str,
        evidence_span_id: str,
        support_role: SupportRole = "corroborating",
        extractor_model: str = "deterministic",
        extraction_confidence: float = 1.0,
        actor_id: str = "system",
        source_version_id: str | None = None,
        recorded_at: str | None = None,
    ) -> None:
        ts = normalize_timestamp(recorded_at) or utc_now()
        claim_row = self.conn.execute(
            "SELECT namespace_id FROM claims WHERE id = ?", (claim_id,)
        ).fetchone()
        if claim_row is None:
            raise KeyError(f"Claim not found: {claim_id}")
        with self.transaction():
            self.conn.execute(
                """
                INSERT OR IGNORE INTO claim_evidence (
                    id, claim_id, evidence_span_id, support_role,
                    extraction_confidence, extractor_model, recorded_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    generate_id("ce"),
                    claim_id,
                    evidence_span_id,
                    support_role,
                    extraction_confidence,
                    extractor_model,
                    ts,
                ),
            )
            self._insert_event(
                ClaimEvent(
                    id=generate_id("cev"),
                    namespace_id=claim_row["namespace_id"],
                    claim_id=claim_id,
                    event_type="CORROBORATED",
                    actor_type="system",
                    actor_id=actor_id,
                    source_version_id=source_version_id,
                    payload={"evidence_span_id": evidence_span_id, "support_role": support_role},
                    recorded_at=ts,
                )
            )

    def add_claim_relation(
        self,
        namespace_id: str,
        from_claim_id: str,
        to_claim_id: str,
        relation_type: RelationType,
        rationale: str = "",
        recorded_by: str = "system",
        recorded_at: str | None = None,
    ) -> ClaimRelation:
        ts = normalize_timestamp(recorded_at) or utc_now()
        rel = ClaimRelation(
            id=generate_id("crel"),
            namespace_id=namespace_id,
            from_claim_id=from_claim_id,
            to_claim_id=to_claim_id,
            relation_type=relation_type,
            rationale=rationale,
            recorded_by=recorded_by,
            recorded_at=ts,
        )
        with self.transaction():
            self.conn.execute(
                """
                INSERT INTO claim_relations (
                    id, namespace_id, from_claim_id, to_claim_id,
                    relation_type, rationale, recorded_by, recorded_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    rel.id,
                    rel.namespace_id,
                    rel.from_claim_id,
                    rel.to_claim_id,
                    rel.relation_type,
                    rel.rationale,
                    rel.recorded_by,
                    rel.recorded_at,
                ),
            )
        return rel

    def get_claim(self, claim_id: str) -> Claim | None:
        row = self.conn.execute("SELECT * FROM claims WHERE id = ?", (claim_id,)).fetchone()
        return self._row_to_claim(row) if row is not None else None

    def get_current_claim_version(self, claim_id: str) -> ClaimVersion | None:
        row = self.conn.execute(
            "SELECT * FROM claim_versions WHERE claim_id = ? AND system_until IS NULL",
            (claim_id,),
        ).fetchone()
        return self._row_to_claim_version(row) if row is not None else None

    def get_candidate_claims(
        self,
        namespace_id: str,
        subject_entity_id: str,
        predicate: str,
        statuses: tuple[ClaimStatus, ...] = ("active", "disputed"),
    ) -> list[tuple[Claim, ClaimVersion]]:
        canonical_pred = normalize_predicate(predicate)
        placeholders = ",".join("?" for _ in statuses)
        rows = self.conn.execute(
            f"""
            SELECT c.*, cv.id AS cv_id, cv.version_no AS cv_version_no,
                   cv.status AS cv_status, cv.confidence AS cv_confidence,
                   cv.valid_from_raw, cv.valid_from_start, cv.valid_from_end, cv.valid_from_precision,
                   cv.valid_until_raw, cv.valid_until_start, cv.valid_until_end, cv.valid_until_precision,
                   cv.observed_at, cv.system_from, cv.system_until, cv.change_event_id
            FROM claims c
            JOIN claim_versions cv ON cv.claim_id = c.id AND cv.system_until IS NULL
            WHERE c.namespace_id = ?
              AND c.subject_entity_id = ?
              AND c.predicate = ?
              AND cv.status IN ({placeholders})
            ORDER BY c.created_at ASC
            """,
            (namespace_id, subject_entity_id, canonical_pred, *statuses),
        ).fetchall()
        return [(self._row_to_claim(r), self._joined_row_to_version(r)) for r in rows]

    # ------------------------------------------------------------------
    # Conflicts & Two-Step Resolution Workflow (INV-7)
    # ------------------------------------------------------------------

    def open_conflict(
        self,
        namespace_id: str,
        canonical_scope_key: str,
        conflict_type: ConflictType,
        summary: str,
        claim_ids: list[str],
        severity: Severity = "medium",
        opened_at: str | None = None,
    ) -> Conflict:
        ts = normalize_timestamp(opened_at) or utc_now()
        with self.transaction():
            existing = self.conn.execute(
                """
                SELECT * FROM conflicts
                WHERE namespace_id = ? AND canonical_scope_key = ?
                  AND status IN ('open', 'proposed')
                LIMIT 1
                """,
                (namespace_id, canonical_scope_key),
            ).fetchone()

            if existing is not None:
                cid = existing["id"]
                for clm_id in claim_ids:
                    self.conn.execute(
                        """
                        INSERT OR IGNORE INTO conflict_claims (conflict_id, claim_id, role)
                        VALUES (?, ?, 'contender')
                        """,
                        (cid, clm_id),
                    )
                self.conn.execute(
                    "UPDATE conflicts SET summary = ? WHERE id = ?",
                    (summary, cid),
                )
            else:
                cid = generate_id("cnf")
                self.conn.execute(
                    """
                    INSERT INTO conflicts (
                        id, namespace_id, canonical_scope_key, conflict_type,
                        status, severity, summary, opened_at
                    ) VALUES (?, ?, ?, ?, 'open', ?, ?, ?)
                    """,
                    (cid, namespace_id, canonical_scope_key, conflict_type, severity, summary, ts),
                )
                for clm_id in claim_ids:
                    self.conn.execute(
                        """
                        INSERT OR IGNORE INTO conflict_claims (conflict_id, claim_id, role)
                        VALUES (?, ?, 'contender')
                        """,
                        (cid, clm_id),
                    )
        return self.get_conflict(cid)  # type: ignore[return-value]

    def get_conflict(self, conflict_id: str) -> Conflict | None:
        row = self.conn.execute("SELECT * FROM conflicts WHERE id = ?", (conflict_id,)).fetchone()
        if row is None:
            return None
        c_rows = self.conn.execute(
            "SELECT claim_id FROM conflict_claims WHERE conflict_id = ? ORDER BY claim_id",
            (conflict_id,),
        ).fetchall()
        return Conflict(
            id=row["id"],
            namespace_id=row["namespace_id"],
            canonical_scope_key=row["canonical_scope_key"],
            conflict_type=row["conflict_type"],
            status=row["status"],
            severity=row["severity"],
            summary=row["summary"],
            proposed_resolution=json.loads(row["proposed_resolution_json"])
            if row["proposed_resolution_json"]
            else None,
            proposed_by=row["proposed_by"],
            resolved_by=row["resolved_by"],
            resolution_note=row["resolution_note"],
            opened_at=row["opened_at"],
            resolved_at=row["resolved_at"],
            claim_ids=[str(r["claim_id"]) for r in c_rows],
        )

    def list_conflicts(
        self,
        namespace_id: str,
        statuses: tuple[ConflictStatus, ...] = ("open", "proposed"),
        claim_ids: set[str] | None = None,
    ) -> list[ConflictView]:
        placeholders = ",".join("?" for _ in statuses)
        rows = self.conn.execute(
            f"""
            SELECT * FROM conflicts
            WHERE namespace_id = ? AND status IN ({placeholders})
            ORDER BY opened_at DESC
            """,
            (namespace_id, *statuses),
        ).fetchall()
        views: list[ConflictView] = []
        for r in rows:
            c_rows = self.conn.execute(
                "SELECT claim_id FROM conflict_claims WHERE conflict_id = ? ORDER BY claim_id",
                (r["id"],),
            ).fetchall()
            c_ids = [str(cr["claim_id"]) for cr in c_rows]
            if claim_ids is not None and not (set(c_ids) & claim_ids):
                continue
            views.append(
                ConflictView(
                    conflict_id=r["id"],
                    status=r["status"],
                    conflict_type=r["conflict_type"],
                    severity=r["severity"],
                    summary=r["summary"],
                    claim_ids=c_ids,
                    proposed_resolution=json.loads(r["proposed_resolution_json"])
                    if r["proposed_resolution_json"]
                    else None,
                    proposed_by=r["proposed_by"],
                )
            )
        return views

    def propose_resolution(
        self,
        conflict_id: str,
        proposal: ResolutionProposal,
    ) -> Conflict:
        """Record an agent's resolution proposal without mutating primary claim versions (INV-7)."""
        conflict = self.get_conflict(conflict_id)
        if conflict is None:
            raise KeyError(f"Conflict not found: {conflict_id}")
        if conflict.status in ("resolved", "dismissed"):
            raise ValueError(f"Conflict {conflict_id} is already {conflict.status}")
        if proposal.action == "accept_winner" and (
            not proposal.winner_claim_id or proposal.winner_claim_id not in conflict.claim_ids
        ):
            raise ValueError("winner_claim_id must be one of the conflict's claim_ids")
        with self.transaction():
            self.conn.execute(
                """
                UPDATE conflicts
                SET status = 'proposed', proposed_resolution_json = ?, proposed_by = ?
                WHERE id = ?
                """,
                (
                    json.dumps(proposal.model_dump()),
                    proposal.proposed_by,
                    conflict_id,
                ),
            )
        return self.get_conflict(conflict_id)  # type: ignore[return-value]

    def apply_resolution(
        self,
        conflict_id: str,
        action: ResolutionAction,
        winner_claim_id: str | None = None,
        resolved_by: str = "human",
        resolution_note: str = "",
        actor_type: ActorType = "human",
        system_time: str | None = None,
    ) -> ResolutionResult:
        """Apply an approved conflict resolution and transition affected claim versions."""
        conflict = self.get_conflict(conflict_id)
        if conflict is None:
            raise KeyError(f"Conflict not found: {conflict_id}")
        if conflict.status in ("resolved", "dismissed"):
            raise ValueError(f"Conflict {conflict_id} is already {conflict.status}")

        ts = normalize_timestamp(system_time) or utc_now()
        superseded_ids: list[str] = []
        retracted_ids: list[str] = []
        active_ids: list[str] = []

        with self.transaction():
            if action == "accept_winner":
                if not winner_claim_id or winner_claim_id not in conflict.claim_ids:
                    raise ValueError("winner_claim_id must belong to conflict")
                winner_ver = self.get_current_claim_version(winner_claim_id)
                assert winner_ver is not None
                if winner_ver.status != "active":
                    self.transition_claim_version(
                        claim_id=winner_claim_id,
                        new_status="active",
                        event_type="RESOLVED",
                        actor_type=actor_type,
                        actor_id=resolved_by,
                        payload={"conflict_id": conflict_id, "role": "winner"},
                        system_time=ts,
                    )
                active_ids.append(winner_claim_id)
                self.conn.execute(
                    "UPDATE conflict_claims SET role = 'winner' WHERE conflict_id = ? AND claim_id = ?",
                    (conflict_id, winner_claim_id),
                )
                for cid in conflict.claim_ids:
                    if cid == winner_claim_id:
                        continue
                    cur = self.get_current_claim_version(cid)
                    if cur is not None and cur.status not in ("tombstoned", "retracted"):
                        close_until = winner_ver.valid_from if winner_ver.valid_from.is_known else cur.valid_until
                        self.transition_claim_version(
                            claim_id=cid,
                            new_status="superseded",
                            event_type="RESOLVED",
                            actor_type=actor_type,
                            actor_id=resolved_by,
                            valid_until=close_until,
                            payload={"conflict_id": conflict_id, "superseded_by": winner_claim_id},
                            system_time=ts,
                        )
                        self.add_claim_relation(
                            namespace_id=conflict.namespace_id,
                            from_claim_id=winner_claim_id,
                            to_claim_id=cid,
                            relation_type="SUPERSEDES",
                            rationale=resolution_note or f"Resolved conflict {conflict_id}",
                            recorded_by=resolved_by,
                            recorded_at=ts,
                        )
                        superseded_ids.append(cid)
                    self.conn.execute(
                        "UPDATE conflict_claims SET role = 'superseded' WHERE conflict_id = ? AND claim_id = ?",
                        (conflict_id, cid),
                    )
                final_status: ConflictStatus = "resolved"

            elif action == "coexist_refine":
                for cid in conflict.claim_ids:
                    cur = self.get_current_claim_version(cid)
                    if cur is not None and cur.status == "disputed":
                        self.transition_claim_version(
                            claim_id=cid,
                            new_status="active",
                            event_type="RESOLVED",
                            actor_type=actor_type,
                            actor_id=resolved_by,
                            payload={"conflict_id": conflict_id, "action": "coexist_refine"},
                            system_time=ts,
                        )
                        active_ids.append(cid)
                final_status = "resolved"

            elif action == "retract_all":
                for cid in conflict.claim_ids:
                    cur = self.get_current_claim_version(cid)
                    if cur is not None and cur.status not in ("tombstoned", "retracted"):
                        self.transition_claim_version(
                            claim_id=cid,
                            new_status="retracted",
                            event_type="RETRACTED",
                            actor_type=actor_type,
                            actor_id=resolved_by,
                            payload={"conflict_id": conflict_id, "action": "retract_all"},
                            system_time=ts,
                        )
                        retracted_ids.append(cid)
                final_status = "resolved"

            else:  # dismiss
                for cid in conflict.claim_ids:
                    cur = self.get_current_claim_version(cid)
                    if cur is not None and cur.status == "disputed":
                        other = self.conn.execute(
                            """
                            SELECT 1 FROM conflict_claims cc
                            JOIN conflicts c ON c.id = cc.conflict_id
                            WHERE cc.claim_id = ? AND c.id <> ? AND c.status IN ('open', 'proposed')
                            LIMIT 1
                            """,
                            (cid, conflict_id),
                        ).fetchone()
                        if other is None:
                            self.transition_claim_version(
                                claim_id=cid,
                                new_status="active",
                                event_type="RESOLVED",
                                actor_type=actor_type,
                                actor_id=resolved_by,
                                payload={"conflict_id": conflict_id, "action": "dismiss"},
                                system_time=ts,
                            )
                            active_ids.append(cid)
                final_status = "dismissed"

            self.conn.execute(
                """
                UPDATE conflicts
                SET status = ?, resolved_by = ?, resolution_note = ?, resolved_at = ?
                WHERE id = ?
                """,
                (final_status, resolved_by, resolution_note, ts, conflict_id),
            )

        return ResolutionResult(
            conflict_id=conflict_id,
            status=final_status,
            winner_claim_id=winner_claim_id if action == "accept_winner" else None,
            superseded_claim_ids=superseded_ids,
            retracted_claim_ids=retracted_ids,
            active_claim_ids=active_ids,
        )

    # ------------------------------------------------------------------
    # Search Indexes (FTS5 + sqlite-vec)
    # ------------------------------------------------------------------

    def _sync_claim_fts(self, claim_id: str) -> None:
        self.conn.execute("DELETE FROM claims_fts WHERE claim_id = ?", (claim_id,))
        row = self.conn.execute(
            """
            SELECT c.id, c.namespace_id, c.predicate, c.object_literal, c.statement,
                   s_ent.canonical_name AS subject_name,
                   o_ent.canonical_name AS object_name,
                   cv.status AS current_status
            FROM claims c
            JOIN entities s_ent ON s_ent.id = c.subject_entity_id
            LEFT JOIN entities o_ent ON o_ent.id = c.object_entity_id
            JOIN claim_versions cv ON cv.claim_id = c.id AND cv.system_until IS NULL
            WHERE c.id = ?
            """,
            (claim_id,),
        ).fetchone()
        if row is None or row["current_status"] in ("retracted", "tombstoned"):
            return
        obj_val = row["object_name"] or row["object_literal"] or ""
        self.conn.execute(
            """
            INSERT INTO claims_fts (
                claim_id, namespace_id, subject_name, predicate, object_value, statement
            ) VALUES (?, ?, ?, ?, ?, ?)
            """,
            (
                row["id"],
                row["namespace_id"],
                row["subject_name"],
                row["predicate"],
                obj_val,
                row["statement"],
            ),
        )

    def index_claim_embedding(
        self,
        claim_id: str,
        namespace_id: str,
        vector: list[float],
    ) -> None:
        if not vector:
            return
        with self.transaction():
            if self.vec_enabled:
                self._ensure_vec_tables(len(vector))
                self.conn.execute(
                    "DELETE FROM claim_embeddings WHERE item_id = ?", (claim_id,)
                )
                self.conn.execute(
                    """
                    INSERT INTO claim_embeddings (item_id, namespace_id, embedding)
                    VALUES (?, ?, ?)
                    """,
                    (claim_id, namespace_id, _pack_f32(vector)),
                )
            else:
                self.conn.execute(
                    """
                    INSERT OR REPLACE INTO claim_embeddings_fallback
                        (claim_id, namespace_id, vector_json)
                    VALUES (?, ?, ?)
                    """,
                    (claim_id, namespace_id, json.dumps(vector)),
                )

    def remove_claim_from_indexes(self, claim_id: str) -> None:
        self.conn.execute("DELETE FROM claims_fts WHERE claim_id = ?", (claim_id,))
        if self.vec_enabled and self._vec_dim is not None:
            self.conn.execute("DELETE FROM claim_embeddings WHERE item_id = ?", (claim_id,))
        self.conn.execute(
            "DELETE FROM claim_embeddings_fallback WHERE claim_id = ?", (claim_id,)
        )

    def rebuild_fts_indexes(self) -> None:
        with self.transaction():
            self.conn.execute("DELETE FROM claims_fts")
            self.conn.execute("DELETE FROM entities_fts")
            claim_ids = [
                r["id"] for r in self.conn.execute("SELECT id FROM claims").fetchall()
            ]
            for cid in claim_ids:
                self._sync_claim_fts(cid)
            ent_ids = [
                r["id"]
                for r in self.conn.execute(
                    "SELECT id FROM entities WHERE merged_into_entity_id IS NULL"
                ).fetchall()
            ]
            for eid in ent_ids:
                self._sync_entity_fts(eid)

    # ------------------------------------------------------------------
    # Bi-Temporal Queries, Trace & Entity History (Section 4.4 & 8.2)
    # ------------------------------------------------------------------

    def query_as_of(
        self,
        namespace: str,
        query: str = "",
        valid_at: str | None = None,
        known_at: str | None = None,
        overlap_mode: OverlapMode = "plausible",
        subject_entity_id: str | None = None,
        predicate: str | None = None,
        qualifiers: dict[str, str] | None = None,
        include_observations: bool = False,
        query_vector: list[float] | None = None,
        limit: int = 20,
    ) -> QueryResponse:
        """Bi-temporal query over (valid_at, known_at) with deterministic epistemic completeness."""
        ns = self.get_namespace(namespace)
        now_ts = utc_now()
        valid_ts = normalize_timestamp(valid_at) or now_ts
        known_ts = normalize_timestamp(known_at) or now_ts
        is_current_query = valid_at is None and known_at is None

        if ns is None:
            return QueryResponse(
                namespace=namespace,
                as_of=AsOfView(valid_at=valid_ts, known_at=known_ts, overlap_mode=overlap_mode),
                epistemic_summary=EpistemicSummary(
                    completeness="insufficient",
                    signals=EpistemicSignals(
                        matched_claim_count=0,
                        direct_evidence_ratio=0.0,
                        open_conflict_count=0,
                        disputed_claim_count=0,
                        unpromoted_observation_count=0,
                        stale_warning=False,
                    ),
                ),
            )

        # 1. Rank candidate claim IDs if text/vector query provided
        rank_scores: dict[str, float] = {}
        has_search_query = bool(query.strip()) or bool(query_vector)
        if query.strip():
            fts_q = _build_fts_query(query)
            if fts_q:
                fts_rows = self.conn.execute(
                    """
                    SELECT claim_id, bm25(claims_fts) AS rank
                    FROM claims_fts
                    WHERE claims_fts MATCH ? AND namespace_id = ?
                    ORDER BY rank
                    LIMIT ?
                    """,
                    (fts_q, ns.id, limit * 5),
                ).fetchall()
                for idx, r in enumerate(fts_rows):
                    rank_scores[r["claim_id"]] = rank_scores.get(r["claim_id"], 0.0) + 1.0 / (60 + idx)

        if query_vector:
            vec_hits = self._search_claims_vec_ids(ns.id, query_vector, limit=limit * 5)
            for idx, cid in enumerate(vec_hits):
                rank_scores[cid] = rank_scores.get(cid, 0.0) + 1.0 / (60 + idx)

        # 2. Fetch transaction-time snapshot at `known_at` directly in SQL (INV-2)
        sql = """
            SELECT c.*, cv.id AS cv_id, cv.version_no AS cv_version_no,
                   cv.status AS cv_status, cv.confidence AS cv_confidence,
                   cv.valid_from_raw, cv.valid_from_start, cv.valid_from_end, cv.valid_from_precision,
                   cv.valid_until_raw, cv.valid_until_start, cv.valid_until_end, cv.valid_until_precision,
                   cv.observed_at, cv.system_from, cv.system_until, cv.change_event_id,
                   s_ent.canonical_name AS subject_name,
                   o_ent.canonical_name AS object_name
            FROM claims c
            JOIN claim_versions cv ON cv.claim_id = c.id
            JOIN entities s_ent ON s_ent.id = c.subject_entity_id
            LEFT JOIN entities o_ent ON o_ent.id = c.object_entity_id
            WHERE c.namespace_id = ?
              AND cv.system_from <= ?
              AND (cv.system_until IS NULL OR cv.system_until > ?)
              AND cv.status NOT IN ('retracted', 'tombstoned')
        """
        params: list[Any] = [ns.id, known_ts, known_ts]
        if subject_entity_id is not None:
            sql += " AND c.subject_entity_id = ?"
            params.append(subject_entity_id)
        if predicate is not None:
            sql += " AND c.predicate = ?"
            params.append(normalize_predicate(predicate))

        rows = self.conn.execute(sql, params).fetchall()

        norm_filter_quals = normalize_qualifiers(qualifiers)
        query_tokens = [t.lower() for t in _FTS_TOKEN_RE.findall(query)] if query.strip() else []

        matched_items: list[tuple[float, ClaimView]] = []
        matched_claim_ids: set[str] = set()
        sources_map: dict[str, SourceSummaryView] = {}
        latest_evidence_ts: str | None = None

        for r in rows:
            claim = self._row_to_claim(r)
            version = self._joined_row_to_version(r)

            # Never leak a claim whose current state is tombstoned (INV-5: 0% Redaction Leak)
            current_ver = self.get_current_claim_version(claim.id)
            if current_ver is not None and current_ver.status == "tombstoned":
                continue

            # Qualifier subset match
            if norm_filter_quals and any(
                claim.qualifiers.get(k) != v for k, v in norm_filter_quals.items()
            ):
                continue

            # Text/vector relevance filter when query is specified
            score = rank_scores.get(claim.id, 0.0)
            if has_search_query and score == 0.0:
                # Fallback substring match (covers historical versions or partial tokens)
                haystack = (
                    f"{r['subject_name']} {claim.predicate} "
                    f"{r['object_name'] or claim.object_literal or ''} "
                    f"{claim.statement} {json.dumps(claim.qualifiers)}"
                ).lower()
                hits = sum(1 for tok in query_tokens if tok in haystack)
                if hits == 0:
                    continue
                score = hits / max(1, len(query_tokens)) * 0.01

            # 3. Valid Time evaluation (strict vs plausible)
            ok, certainty = evaluate_temporal_match(
                version=version,
                valid_at=valid_ts,
                overlap_mode=overlap_mode,
                is_current_query=is_current_query,
            )
            if not ok:
                continue

            evidence_views = self._load_claim_evidence_views(claim.id, include_redacted=False)
            for ev in evidence_views:
                if ev.source_id not in sources_map:
                    sources_map[ev.source_id] = SourceSummaryView(
                        source_id=ev.source_id, uri=ev.uri, source_type=ev.source_type
                    )
            ev_latest = self._latest_evidence_timestamp(claim.id)
            if ev_latest and (latest_evidence_ts is None or ev_latest > latest_evidence_ts):
                latest_evidence_ts = ev_latest

            derived_parents = self._load_derived_from_ids(claim.id)
            obj_val = r["object_name"] or claim.object_literal or ""
            view = ClaimView(
                claim_id=claim.id,
                kind=claim.kind,
                subject=SubjectRefView(
                    entity_id=claim.subject_entity_id,
                    canonical_name=r["subject_name"],
                ),
                predicate=claim.predicate,
                object=ObjectRefView(entity_id=claim.object_entity_id, value=obj_val),
                qualifiers=claim.qualifiers,
                statement=claim.statement,
                status=version.status,
                confidence=version.confidence,
                temporal=TemporalView(
                    valid_from=version.valid_from.to_view(),
                    valid_until=version.valid_until.to_view(),
                    observed_at=version.observed_at,
                    certainty=certainty,
                ),
                evidence=evidence_views,
                derived_from_claim_ids=derived_parents,
            )
            # Prefer active > disputed > superseded, then relevance score, then confidence
            status_boost = 0.2 if version.status == "active" else (0.1 if version.status == "disputed" else 0.0)
            matched_items.append((score + status_boost + version.confidence * 0.05, view))

        matched_items.sort(key=lambda x: x[0], reverse=True)
        final_claims = [item[1] for item in matched_items[:limit]]
        matched_claim_ids = {c.claim_id for c in final_claims}

        # 4. Conflicts touching matched claims
        conflicts = (
            self.list_conflicts(ns.id, statuses=("open", "proposed"), claim_ids=matched_claim_ids)
            if matched_claim_ids
            else []
        )

        # 5. Pending observations related to query / subject
        pending_obs = self.list_observations(
            namespace_id=ns.id,
            status="pending",
            query_text=query if query.strip() else None,
            subject_entity_id=subject_entity_id,
            limit=limit,
        )
        obs_views = (
            [
                ObservationView(
                    observation_id=o.id,
                    subject_text=o.subject_text,
                    predicate=o.predicate,
                    object_text=o.object_text,
                    statement=o.statement,
                    qualifiers=o.qualifiers,
                    status=o.status,
                    confidence=o.confidence,
                    writer_agent_id=o.writer_agent_id,
                    recorded_at=o.recorded_at,
                )
                for o in pending_obs
            ]
            if include_observations
            else []
        )

        # 6. Deterministic epistemic completeness (Section 8.3)
        matched_count = len(final_claims)
        direct_grounded = sum(
            1 for c in final_claims if c.kind == "direct" and len(c.evidence) > 0
        )
        direct_ratio = (direct_grounded / matched_count) if matched_count > 0 else 0.0
        disputed_count = sum(1 for c in final_claims if c.status == "disputed")
        open_conflict_count = len(conflicts)
        unpromoted_obs_count = len(pending_obs)

        stale_days = int(ns.config.get("stale_threshold_days", 180))
        stale_warning = False
        if latest_evidence_ts is not None and stale_days > 0:
            delta = parse_timestamp(valid_ts) - parse_timestamp(latest_evidence_ts)
            if delta > timedelta(days=stale_days):
                stale_warning = True

        completeness = self._compute_completeness(
            matched_claim_count=matched_count,
            direct_evidence_ratio=direct_ratio,
            open_conflict_count=open_conflict_count,
            disputed_claim_count=disputed_count,
            unpromoted_observation_count=unpromoted_obs_count,
            stale_warning=stale_warning,
        )

        return QueryResponse(
            namespace=ns.slug,
            as_of=AsOfView(valid_at=valid_ts, known_at=known_ts, overlap_mode=overlap_mode),
            claims=final_claims,
            conflicts=conflicts,
            observations=obs_views,
            epistemic_summary=EpistemicSummary(
                completeness=completeness,
                signals=EpistemicSignals(
                    matched_claim_count=matched_count,
                    direct_evidence_ratio=round(direct_ratio, 4),
                    open_conflict_count=open_conflict_count,
                    disputed_claim_count=disputed_count,
                    unpromoted_observation_count=unpromoted_obs_count,
                    stale_warning=stale_warning,
                ),
            ),
            sources=list(sources_map.values()),
        )

    @staticmethod
    def _compute_completeness(
        matched_claim_count: int,
        direct_evidence_ratio: float,
        open_conflict_count: int,
        disputed_claim_count: int,
        unpromoted_observation_count: int,
        stale_warning: bool,
    ) -> Completeness:
        if matched_claim_count == 0 or direct_evidence_ratio < 0.5:
            return "insufficient"
        if (
            open_conflict_count > 0
            or disputed_claim_count > 0
            or stale_warning
            or unpromoted_observation_count > 0
            or direct_evidence_ratio < 0.8
        ):
            return "partial"
        return "sufficient"

    def trace_claim(self, claim_id: str) -> TraceClaimResponse:
        """Return full provenance, version history, relations, and audit events for a claim."""
        claim = self.get_claim(claim_id)
        if claim is None:
            raise KeyError(f"Claim not found: {claim_id}")
        ver_rows = self.conn.execute(
            "SELECT * FROM claim_versions WHERE claim_id = ? ORDER BY version_no ASC",
            (claim_id,),
        ).fetchall()
        versions = [self._row_to_claim_version(r) for r in ver_rows]
        current_ver = versions[-1]

        evidence = self._load_claim_evidence_views(claim_id, include_redacted=False)
        derived_from = self._load_derived_from_ids(claim_id)
        dep_rows = self.conn.execute(
            """
            SELECT from_claim_id FROM claim_relations
            WHERE to_claim_id = ? AND relation_type = 'DERIVED_FROM'
            """,
            (claim_id,),
        ).fetchall()
        dependents = [str(r["from_claim_id"]) for r in dep_rows]

        rel_rows = self.conn.execute(
            """
            SELECT * FROM claim_relations
            WHERE from_claim_id = ? OR to_claim_id = ?
            ORDER BY recorded_at ASC
            """,
            (claim_id, claim_id),
        ).fetchall()
        relations = [
            ClaimRelation(
                id=r["id"],
                namespace_id=r["namespace_id"],
                from_claim_id=r["from_claim_id"],
                to_claim_id=r["to_claim_id"],
                relation_type=r["relation_type"],
                rationale=r["rationale"],
                recorded_by=r["recorded_by"],
                recorded_at=r["recorded_at"],
            )
            for r in rel_rows
        ]

        ev_rows = self.conn.execute(
            "SELECT * FROM claim_events WHERE claim_id = ? ORDER BY recorded_at ASC",
            (claim_id,),
        ).fetchall()
        events = [
            ClaimEvent(
                id=r["id"],
                namespace_id=r["namespace_id"],
                claim_id=r["claim_id"],
                event_type=r["event_type"],
                actor_type=r["actor_type"],
                actor_id=r["actor_id"],
                source_version_id=r["source_version_id"],
                payload=json.loads(r["payload_json"]),
                recorded_at=r["recorded_at"],
            )
            for r in ev_rows
        ]

        return TraceClaimResponse(
            claim=claim,
            current_version=current_ver,
            version_history=versions,
            evidence=evidence,
            derived_from_claim_ids=derived_from,
            dependent_claim_ids=dependents,
            relations=relations,
            events=events,
        )

    def get_entity_history(
        self,
        namespace: str,
        entity_id_or_name: str,
        known_at: str | None = None,
    ) -> EntityHistoryResponse:
        """Return chronological claim timeline & supersession chain for an entity."""
        ns = self.get_namespace(namespace)
        if ns is None:
            raise KeyError(f"Namespace not found: {namespace}")
        entity = self.get_entity(entity_id_or_name) or self.find_entity_by_alias(
            ns.id, entity_id_or_name
        )
        if entity is None or entity.namespace_id != ns.id:
            raise KeyError(f"Entity not found in namespace '{namespace}': {entity_id_or_name}")

        known_ts = normalize_timestamp(known_at) or utc_now()
        rows = self.conn.execute(
            """
            SELECT c.*, cv.id AS cv_id, cv.version_no AS cv_version_no,
                   cv.status AS cv_status, cv.confidence AS cv_confidence,
                   cv.valid_from_raw, cv.valid_from_start, cv.valid_from_end, cv.valid_from_precision,
                   cv.valid_until_raw, cv.valid_until_start, cv.valid_until_end, cv.valid_until_precision,
                   cv.observed_at, cv.system_from, cv.system_until, cv.change_event_id,
                   o_ent.canonical_name AS object_name
            FROM claims c
            JOIN claim_versions cv ON cv.claim_id = c.id
            LEFT JOIN entities o_ent ON o_ent.id = c.object_entity_id
            WHERE c.namespace_id = ?
              AND c.subject_entity_id = ?
              AND cv.system_from <= ?
              AND (cv.system_until IS NULL OR cv.system_until > ?)
              AND cv.status <> 'tombstoned'
            ORDER BY COALESCE(cv.valid_from_start, cv.observed_at, cv.system_from) ASC
            """,
            (ns.id, entity.id, known_ts, known_ts),
        ).fetchall()

        timeline: list[EntityHistoryEntry] = []
        claim_ids: set[str] = set()
        for r in rows:
            claim = self._row_to_claim(r)
            ver = self._joined_row_to_version(r)
            # Never leak tombstoned claims even on historical known_at
            cur = self.get_current_claim_version(claim.id)
            if cur is not None and cur.status == "tombstoned":
                continue

            claim_ids.add(claim.id)
            sup_by = self.conn.execute(
                """
                SELECT from_claim_id FROM claim_relations
                WHERE to_claim_id = ? AND relation_type = 'SUPERSEDES'
                LIMIT 1
                """,
                (claim.id,),
            ).fetchone()
            sup_of = self.conn.execute(
                """
                SELECT to_claim_id FROM claim_relations
                WHERE from_claim_id = ? AND relation_type = 'SUPERSEDES'
                LIMIT 1
                """,
                (claim.id,),
            ).fetchone()
            ev_count = self.conn.execute(
                """
                SELECT COUNT(*) AS cnt FROM claim_evidence ce
                JOIN evidence_spans es ON es.id = ce.evidence_span_id
                WHERE ce.claim_id = ? AND es.is_redacted = 0
                """,
                (claim.id,),
            ).fetchone()["cnt"]

            timeline.append(
                EntityHistoryEntry(
                    claim_id=claim.id,
                    predicate=claim.predicate,
                    object=ObjectRefView(
                        entity_id=claim.object_entity_id,
                        value=r["object_name"] or claim.object_literal or "",
                    ),
                    qualifiers=claim.qualifiers,
                    statement=claim.statement,
                    status=ver.status,
                    confidence=ver.confidence,
                    valid_from=ver.valid_from,
                    valid_until=ver.valid_until,
                    observed_at=ver.observed_at,
                    system_from=ver.system_from,
                    superseded_by_claim_id=sup_by["from_claim_id"] if sup_by else None,
                    supersedes_claim_id=sup_of["to_claim_id"] if sup_of else None,
                    evidence_count=int(ev_count),
                )
            )

        conflicts = (
            self.list_conflicts(ns.id, statuses=("open", "proposed"), claim_ids=claim_ids)
            if claim_ids
            else []
        )

        return EntityHistoryResponse(
            namespace=ns.slug,
            entity=entity,
            aliases=self.get_entity_aliases(entity.id),
            timeline=timeline,
            conflicts=conflicts,
        )

    # ------------------------------------------------------------------
    # Internal Helpers
    # ------------------------------------------------------------------

    def _search_claims_vec_ids(
        self,
        namespace_id: str,
        vector: list[float],
        limit: int,
        min_similarity: float = 0.25,
    ) -> list[str]:
        if self.vec_enabled and self._vec_dim is None:
            self._load_vec_dim_meta()
        if self.vec_enabled and self._vec_dim == len(vector):
            rows = self.conn.execute(
                """
                SELECT item_id, distance FROM claim_embeddings
                WHERE embedding MATCH ? AND namespace_id = ? AND k = ?
                """,
                (_pack_f32(vector), namespace_id, limit),
            ).fetchall()
            return [
                str(r["item_id"])
                for r in rows
                if (1.0 - float(r["distance"])) >= min_similarity
            ]
        rows = self.conn.execute(
            "SELECT claim_id, vector_json FROM claim_embeddings_fallback WHERE namespace_id = ?",
            (namespace_id,),
        ).fetchall()
        scored = [
            (r["claim_id"], 1.0 - _cosine_distance(vector, json.loads(r["vector_json"])))
            for r in rows
        ]
        scored = [item for item in scored if item[1] >= min_similarity]
        scored.sort(key=lambda x: x[1], reverse=True)
        return [cid for cid, _ in scored[:limit]]

    def _load_claim_evidence_views(
        self,
        claim_id: str,
        include_redacted: bool = False,
    ) -> list[ClaimEvidenceView]:
        sql = """
            SELECT es.id AS span_id, es.char_start, es.char_end, es.line_start, es.line_end,
                   es.excerpt, es.is_redacted,
                   sv.id AS sv_id, s.id AS source_id, s.source_type, s.uri,
                   ce.support_role
            FROM claim_evidence ce
            JOIN evidence_spans es ON es.id = ce.evidence_span_id
            JOIN source_versions sv ON sv.id = es.source_version_id
            JOIN sources s ON s.id = sv.source_id
            WHERE ce.claim_id = ?
        """
        if not include_redacted:
            sql += " AND es.is_redacted = 0 AND sv.is_redacted = 0"
        sql += " ORDER BY ce.recorded_at ASC"
        rows = self.conn.execute(sql, (claim_id,)).fetchall()
        return [
            ClaimEvidenceView(
                evidence_span_id=r["span_id"],
                source_id=r["source_id"],
                source_version_id=r["sv_id"],
                source_type=r["source_type"],
                uri=r["uri"],
                excerpt=r["excerpt"],
                support_role=r["support_role"],
                char_start=int(r["char_start"]),
                char_end=int(r["char_end"]),
                line_start=r["line_start"],
                line_end=r["line_end"],
            )
            for r in rows
        ]

    def _latest_evidence_timestamp(self, claim_id: str) -> str | None:
        row = self.conn.execute(
            """
            SELECT MAX(COALESCE(sv.source_created_at, sv.recorded_at)) AS latest_ts
            FROM claim_evidence ce
            JOIN evidence_spans es ON es.id = ce.evidence_span_id
            JOIN source_versions sv ON sv.id = es.source_version_id
            WHERE ce.claim_id = ? AND es.is_redacted = 0 AND sv.is_redacted = 0
            """,
            (claim_id,),
        ).fetchone()
        return row["latest_ts"] if row and row["latest_ts"] else None

    def _load_derived_from_ids(self, claim_id: str) -> list[str]:
        rows = self.conn.execute(
            """
            SELECT to_claim_id FROM claim_relations
            WHERE from_claim_id = ? AND relation_type = 'DERIVED_FROM'
            ORDER BY recorded_at ASC
            """,
            (claim_id,),
        ).fetchall()
        return [str(r["to_claim_id"]) for r in rows]

    def _insert_event(self, event: ClaimEvent) -> None:
        self.conn.execute(
            """
            INSERT INTO claim_events (
                id, namespace_id, claim_id, event_type, actor_type,
                actor_id, source_version_id, payload_json, recorded_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                event.id,
                event.namespace_id,
                event.claim_id,
                event.event_type,
                event.actor_type,
                event.actor_id,
                event.source_version_id,
                json.dumps(event.payload),
                event.recorded_at,
            ),
        )

    def _insert_claim_version(self, v: ClaimVersion) -> None:
        self.conn.execute(
            """
            INSERT INTO claim_versions (
                id, claim_id, version_no, status, confidence,
                valid_from_raw, valid_from_start, valid_from_end, valid_from_precision,
                valid_until_raw, valid_until_start, valid_until_end, valid_until_precision,
                observed_at, system_from, system_until, change_event_id
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                v.id,
                v.claim_id,
                v.version_no,
                v.status,
                v.confidence,
                v.valid_from.raw_expression,
                v.valid_from.normalized_start,
                v.valid_from.normalized_end,
                v.valid_from.precision,
                v.valid_until.raw_expression,
                v.valid_until.normalized_start,
                v.valid_until.normalized_end,
                v.valid_until.precision,
                v.observed_at,
                v.system_from,
                v.system_until,
                v.change_event_id,
            ),
        )

    @staticmethod
    def _row_to_source(r: sqlite3.Row) -> Source:
        return Source(
            id=r["id"],
            namespace_id=r["namespace_id"],
            uri=r["uri"],
            title=r["title"],
            source_type=r["source_type"],
            domain_category=r["domain_category"],
            writer_agent_id=r["writer_agent_id"],
            status=r["status"],
            created_at=r["created_at"],
        )

    @staticmethod
    def _row_to_source_version(r: sqlite3.Row) -> SourceVersion:
        return SourceVersion(
            id=r["id"],
            source_id=r["source_id"],
            version_no=int(r["version_no"]),
            content_hash=r["content_hash"],
            raw_content=r["raw_content"],
            metadata=json.loads(r["metadata_json"]),
            source_created_at=r["source_created_at"],
            recorded_at=r["recorded_at"],
            is_redacted=bool(r["is_redacted"]),
            redaction_reason=r["redaction_reason"],
            redacted_at=r["redacted_at"],
        )

    @staticmethod
    def _row_to_entity(r: sqlite3.Row) -> Entity:
        return Entity(
            id=r["id"],
            namespace_id=r["namespace_id"],
            canonical_name=r["canonical_name"],
            entity_type=r["entity_type"],
            description=r["description"],
            merged_into_entity_id=r["merged_into_entity_id"],
            created_at=r["created_at"],
            updated_at=r["updated_at"],
        )

    @staticmethod
    def _row_to_observation(r: sqlite3.Row) -> Observation:
        return Observation(
            id=r["id"],
            namespace_id=r["namespace_id"],
            source_version_id=r["source_version_id"],
            writer_agent_id=r["writer_agent_id"],
            subject_text=r["subject_text"],
            subject_entity_id=r["subject_entity_id"],
            predicate=r["predicate"],
            object_text=r["object_text"],
            statement=r["statement"],
            qualifiers=json.loads(r["qualifiers_json"]),
            temporal=json.loads(r["temporal_json"]),
            status=r["status"],
            promoted_claim_id=r["promoted_claim_id"],
            confidence=float(r["confidence"]),
            recorded_at=r["recorded_at"],
        )

    @staticmethod
    def _row_to_claim(r: sqlite3.Row) -> Claim:
        return Claim(
            id=r["id"],
            namespace_id=r["namespace_id"],
            kind=r["kind"],
            subject_entity_id=r["subject_entity_id"],
            predicate=r["predicate"],
            object_entity_id=r["object_entity_id"],
            object_literal=r["object_literal"],
            qualifiers=json.loads(r["qualifiers_json"]),
            canonical_scope_key=r["canonical_scope_key"],
            statement=r["statement"],
            domain_category=r["domain_category"],
            created_at=r["created_at"],
        )

    @staticmethod
    def _row_to_claim_version(r: sqlite3.Row) -> ClaimVersion:
        return ClaimVersion(
            id=r["id"],
            claim_id=r["claim_id"],
            version_no=int(r["version_no"]),
            status=r["status"],
            confidence=float(r["confidence"]),
            valid_from=FuzzyTimeBound(
                raw_expression=r["valid_from_raw"],
                normalized_start=r["valid_from_start"],
                normalized_end=r["valid_from_end"],
                precision=r["valid_from_precision"],
            ),
            valid_until=FuzzyTimeBound(
                raw_expression=r["valid_until_raw"],
                normalized_start=r["valid_until_start"],
                normalized_end=r["valid_until_end"],
                precision=r["valid_until_precision"],
            ),
            observed_at=r["observed_at"],
            system_from=r["system_from"],
            system_until=r["system_until"],
            change_event_id=r["change_event_id"],
        )

    @staticmethod
    def _joined_row_to_version(r: sqlite3.Row) -> ClaimVersion:
        return ClaimVersion(
            id=r["cv_id"],
            claim_id=r["id"],
            version_no=int(r["cv_version_no"]),
            status=r["cv_status"],
            confidence=float(r["cv_confidence"]),
            valid_from=FuzzyTimeBound(
                raw_expression=r["valid_from_raw"],
                normalized_start=r["valid_from_start"],
                normalized_end=r["valid_from_end"],
                precision=r["valid_from_precision"],
            ),
            valid_until=FuzzyTimeBound(
                raw_expression=r["valid_until_raw"],
                normalized_start=r["valid_until_start"],
                normalized_end=r["valid_until_end"],
                precision=r["valid_until_precision"],
            ),
            observed_at=r["observed_at"],
            system_from=r["system_from"],
            system_until=r["system_until"],
            change_event_id=r["change_event_id"],
        )
