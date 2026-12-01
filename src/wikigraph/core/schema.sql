PRAGMA foreign_keys = ON;
PRAGMA journal_mode = WAL;

-- Metadata for schema & rebuildable vector index dimensions
CREATE TABLE IF NOT EXISTS index_meta (
    key   TEXT PRIMARY KEY,
    value TEXT NOT NULL
);

-- 1. Isolation scopes (Namespaces)
CREATE TABLE IF NOT EXISTS namespaces (
    id          TEXT PRIMARY KEY,
    slug        TEXT NOT NULL UNIQUE,
    name        TEXT NOT NULL,
    config_json TEXT NOT NULL DEFAULT '{}',
    created_at  TEXT NOT NULL
);

-- 2. Logical sources
CREATE TABLE IF NOT EXISTS sources (
    id              TEXT PRIMARY KEY,
    namespace_id    TEXT NOT NULL REFERENCES namespaces(id),
    uri             TEXT NOT NULL,
    title           TEXT NOT NULL,
    source_type     TEXT NOT NULL
                    CHECK (source_type IN ('accepted_adr', 'rfc_draft', 'code_doc', 'readme', 'meeting_note', 'agent_note')),
    domain_category TEXT NOT NULL DEFAULT 'general'
                    CHECK (domain_category IN ('architecture_decision', 'runtime_behavior', 'project_schedule', 'general')),
    writer_agent_id TEXT,
    status          TEXT NOT NULL DEFAULT 'active'
                    CHECK (status IN ('active', 'redacted', 'tombstoned')),
    created_at      TEXT NOT NULL,
    UNIQUE (namespace_id, uri)
);

-- 3. Immutable source versions
CREATE TABLE IF NOT EXISTS source_versions (
    id                TEXT PRIMARY KEY,
    source_id         TEXT NOT NULL REFERENCES sources(id),
    version_no        INTEGER NOT NULL,
    content_hash      TEXT NOT NULL,
    raw_content       TEXT,
    metadata_json     TEXT NOT NULL DEFAULT '{}',
    source_created_at TEXT,
    recorded_at       TEXT NOT NULL,
    is_redacted       INTEGER NOT NULL DEFAULT 0 CHECK (is_redacted IN (0, 1)),
    redaction_reason  TEXT,
    redacted_at       TEXT,
    UNIQUE (source_id, version_no),
    UNIQUE (source_id, content_hash)
);

-- 4. Verbatim evidence spans bound to immutable source_versions
CREATE TABLE IF NOT EXISTS evidence_spans (
    id                TEXT PRIMARY KEY,
    source_version_id TEXT NOT NULL REFERENCES source_versions(id),
    char_start        INTEGER NOT NULL,
    char_end          INTEGER NOT NULL,
    line_start        INTEGER,
    line_end          INTEGER,
    excerpt           TEXT NOT NULL,
    excerpt_hash      TEXT NOT NULL,
    is_redacted       INTEGER NOT NULL DEFAULT 0 CHECK (is_redacted IN (0, 1)),
    recorded_at       TEXT NOT NULL,
    CHECK (char_end >= char_start)
);

-- 5. Canonical entities
CREATE TABLE IF NOT EXISTS entities (
    id                    TEXT PRIMARY KEY,
    namespace_id          TEXT NOT NULL REFERENCES namespaces(id),
    canonical_name        TEXT NOT NULL,
    entity_type           TEXT NOT NULL,
    description           TEXT NOT NULL DEFAULT '',
    merged_into_entity_id TEXT REFERENCES entities(id),
    created_at            TEXT NOT NULL,
    updated_at            TEXT NOT NULL
);

-- 6. Entity aliases for resolution
CREATE TABLE IF NOT EXISTS entity_aliases (
    id                TEXT PRIMARY KEY,
    namespace_id      TEXT NOT NULL REFERENCES namespaces(id),
    entity_id         TEXT NOT NULL REFERENCES entities(id),
    alias             TEXT NOT NULL,
    normalized_alias  TEXT NOT NULL,
    alias_type        TEXT NOT NULL DEFAULT 'mention'
                      CHECK (alias_type IN ('exact', 'acronym', 'email', 'handle', 'mention')),
    confidence        REAL NOT NULL DEFAULT 1.0,
    source_version_id TEXT REFERENCES source_versions(id),
    UNIQUE (namespace_id, entity_id, normalized_alias)
);

-- 7. Predicate registry (scoped cardinality & schema)
CREATE TABLE IF NOT EXISTS predicate_registry (
    id                  TEXT PRIMARY KEY,
    namespace_id        TEXT REFERENCES namespaces(id),
    predicate           TEXT NOT NULL,
    cardinality         TEXT NOT NULL CHECK (cardinality IN ('single', 'multi')),
    domain_category     TEXT NOT NULL DEFAULT 'general'
                        CHECK (domain_category IN ('architecture_decision', 'runtime_behavior', 'project_schedule', 'general')),
    value_type          TEXT NOT NULL DEFAULT 'any' CHECK (value_type IN ('entity', 'literal', 'any')),
    qualifier_keys_json TEXT NOT NULL DEFAULT '[]',
    description         TEXT NOT NULL DEFAULT '',
    is_builtin          INTEGER NOT NULL DEFAULT 0,
    UNIQUE (namespace_id, predicate)
);

-- 8. Immutable grounded claim identities (Hybrid: Structured + Natural Language)
CREATE TABLE IF NOT EXISTS claims (
    id                  TEXT PRIMARY KEY,
    namespace_id        TEXT NOT NULL REFERENCES namespaces(id),
    kind                TEXT NOT NULL CHECK (kind IN ('direct', 'inferred')),
    subject_entity_id   TEXT NOT NULL REFERENCES entities(id),
    predicate           TEXT NOT NULL,
    object_entity_id    TEXT REFERENCES entities(id),
    object_literal      TEXT,
    qualifiers_json     TEXT NOT NULL DEFAULT '{}',
    canonical_scope_key TEXT NOT NULL,
    statement           TEXT NOT NULL,
    domain_category     TEXT NOT NULL DEFAULT 'general'
                        CHECK (domain_category IN ('architecture_decision', 'runtime_behavior', 'project_schedule', 'general')),
    created_at          TEXT NOT NULL,
    CHECK (object_entity_id IS NOT NULL OR object_literal IS NOT NULL)
);

-- 9. Unverified / agent observation staging layer
CREATE TABLE IF NOT EXISTS observations (
    id                TEXT PRIMARY KEY,
    namespace_id      TEXT NOT NULL REFERENCES namespaces(id),
    source_version_id TEXT REFERENCES source_versions(id),
    writer_agent_id   TEXT,
    subject_text      TEXT NOT NULL,
    subject_entity_id TEXT REFERENCES entities(id),
    predicate         TEXT NOT NULL,
    object_text       TEXT NOT NULL,
    statement         TEXT NOT NULL,
    qualifiers_json   TEXT NOT NULL DEFAULT '{}',
    temporal_json     TEXT NOT NULL DEFAULT '{}',
    status            TEXT NOT NULL DEFAULT 'pending'
                      CHECK (status IN ('pending', 'promoted', 'rejected', 'expired')),
    promoted_claim_id TEXT REFERENCES claims(id),
    confidence        REAL NOT NULL DEFAULT 0.5,
    recorded_at       TEXT NOT NULL
);

-- 10. Append-only lifecycle & audit log
CREATE TABLE IF NOT EXISTS claim_events (
    id                TEXT PRIMARY KEY,
    namespace_id      TEXT NOT NULL REFERENCES namespaces(id),
    claim_id          TEXT REFERENCES claims(id),
    event_type        TEXT NOT NULL,
    actor_type        TEXT NOT NULL CHECK (actor_type IN ('system', 'agent', 'human')),
    actor_id          TEXT NOT NULL,
    source_version_id TEXT REFERENCES source_versions(id),
    payload_json      TEXT NOT NULL DEFAULT '{}',
    recorded_at       TEXT NOT NULL
);

-- 11. Bi-Temporal claim state versions (Valid Time x Transaction/System Time)
CREATE TABLE IF NOT EXISTS claim_versions (
    id                    TEXT PRIMARY KEY,
    claim_id              TEXT NOT NULL REFERENCES claims(id),
    version_no            INTEGER NOT NULL,
    status                TEXT NOT NULL
                          CHECK (status IN ('active', 'superseded', 'disputed', 'retracted', 'tombstoned')),
    confidence            REAL NOT NULL CHECK (confidence >= 0.0 AND confidence <= 1.0),

    -- Valid Time: start (Fuzzy Bound)
    valid_from_raw        TEXT,
    valid_from_start      TEXT,
    valid_from_end        TEXT,
    valid_from_precision  TEXT NOT NULL DEFAULT 'unknown'
                          CHECK (valid_from_precision IN ('exact', 'day', 'month', 'quarter', 'year', 'unknown')),

    -- Valid Time: end (Fuzzy Bound)
    valid_until_raw       TEXT,
    valid_until_start     TEXT,
    valid_until_end       TEXT,
    valid_until_precision TEXT NOT NULL DEFAULT 'unknown'
                          CHECK (valid_until_precision IN ('exact', 'day', 'month', 'quarter', 'year', 'unknown')),

    -- Present-tense observation timestamp (avoids inventing valid_from)
    observed_at           TEXT,

    -- Transaction / System Time
    system_from           TEXT NOT NULL,
    system_until          TEXT,

    change_event_id       TEXT REFERENCES claim_events(id),
    UNIQUE (claim_id, version_no)
);

-- 12. Claim <-> Evidence span provenance join (many-to-many)
CREATE TABLE IF NOT EXISTS claim_evidence (
    id                    TEXT PRIMARY KEY,
    claim_id              TEXT NOT NULL REFERENCES claims(id),
    evidence_span_id      TEXT NOT NULL REFERENCES evidence_spans(id),
    support_role          TEXT NOT NULL
                          CHECK (support_role IN ('primary', 'corroborating', 'derived_input', 'contradicting')),
    extraction_confidence REAL NOT NULL DEFAULT 1.0,
    extractor_model       TEXT NOT NULL,
    recorded_at           TEXT NOT NULL,
    UNIQUE (claim_id, evidence_span_id, support_role)
);

-- 13. Semantic claim graph
CREATE TABLE IF NOT EXISTS claim_relations (
    id            TEXT PRIMARY KEY,
    namespace_id  TEXT NOT NULL REFERENCES namespaces(id),
    from_claim_id TEXT NOT NULL REFERENCES claims(id),
    to_claim_id   TEXT NOT NULL REFERENCES claims(id),
    relation_type TEXT NOT NULL
                  CHECK (relation_type IN ('SUPERSEDES', 'REFINES', 'CORROBORATES', 'DERIVED_FROM', 'CONFLICTS_WITH')),
    rationale     TEXT NOT NULL DEFAULT '',
    recorded_by   TEXT NOT NULL,
    recorded_at   TEXT NOT NULL,
    CHECK (from_claim_id <> to_claim_id)
);

-- 14. Conflict resolution workflow tickets (supports 2+ claims)
CREATE TABLE IF NOT EXISTS conflicts (
    id                       TEXT PRIMARY KEY,
    namespace_id             TEXT NOT NULL REFERENCES namespaces(id),
    canonical_scope_key      TEXT NOT NULL,
    conflict_type            TEXT NOT NULL
                             CHECK (conflict_type IN ('value_contradiction', 'temporal_overlap', 'authority_clash', 'inference_clash')),
    status                   TEXT NOT NULL DEFAULT 'open'
                             CHECK (status IN ('open', 'proposed', 'resolved', 'dismissed')),
    severity                 TEXT NOT NULL DEFAULT 'medium'
                             CHECK (severity IN ('low', 'medium', 'high')),
    summary                  TEXT NOT NULL,
    proposed_resolution_json TEXT,
    proposed_by              TEXT,
    resolved_by              TEXT,
    resolution_note          TEXT,
    opened_at                TEXT NOT NULL,
    resolved_at              TEXT
);

CREATE TABLE IF NOT EXISTS conflict_claims (
    conflict_id TEXT NOT NULL REFERENCES conflicts(id),
    claim_id    TEXT NOT NULL REFERENCES claims(id),
    role        TEXT NOT NULL DEFAULT 'contender'
                CHECK (role IN ('contender', 'winner', 'superseded', 'context')),
    PRIMARY KEY (conflict_id, claim_id)
);

-- 15. Scoped source authority rules
CREATE TABLE IF NOT EXISTS source_authority_rules (
    id               TEXT PRIMARY KEY,
    namespace_id     TEXT REFERENCES namespaces(id),
    domain_category  TEXT NOT NULL
                     CHECK (domain_category IN ('architecture_decision', 'runtime_behavior', 'project_schedule', 'general')),
    source_type      TEXT NOT NULL
                     CHECK (source_type IN ('accepted_adr', 'rfc_draft', 'code_doc', 'readme', 'meeting_note', 'agent_note')),
    authority_weight INTEGER NOT NULL CHECK (authority_weight >= 0 AND authority_weight <= 100),
    UNIQUE (namespace_id, domain_category, source_type)
);

-- Performance & NULL-safe unique indexes
CREATE UNIQUE INDEX IF NOT EXISTS idx_predicate_global_unique
    ON predicate_registry(predicate) WHERE namespace_id IS NULL;
CREATE UNIQUE INDEX IF NOT EXISTS idx_authority_global_unique
    ON source_authority_rules(domain_category, source_type) WHERE namespace_id IS NULL;
CREATE INDEX IF NOT EXISTS idx_claim_versions_current
    ON claim_versions(claim_id) WHERE system_until IS NULL;
CREATE INDEX IF NOT EXISTS idx_claim_versions_sys_time
    ON claim_versions(system_from, system_until);
CREATE INDEX IF NOT EXISTS idx_claims_scope
    ON claims(namespace_id, canonical_scope_key);
CREATE INDEX IF NOT EXISTS idx_claims_subject_pred
    ON claims(namespace_id, subject_entity_id, predicate);
CREATE INDEX IF NOT EXISTS idx_aliases_lookup
    ON entity_aliases(namespace_id, normalized_alias);
CREATE INDEX IF NOT EXISTS idx_conflicts_open
    ON conflicts(namespace_id, status) WHERE status IN ('open', 'proposed');
CREATE INDEX IF NOT EXISTS idx_evidence_source_version
    ON evidence_spans(source_version_id);
CREATE INDEX IF NOT EXISTS idx_claim_evidence_span
    ON claim_evidence(evidence_span_id);
CREATE INDEX IF NOT EXISTS idx_claim_evidence_claim
    ON claim_evidence(claim_id);
CREATE INDEX IF NOT EXISTS idx_claim_relations_from
    ON claim_relations(from_claim_id, relation_type);
CREATE INDEX IF NOT EXISTS idx_claim_relations_to
    ON claim_relations(to_claim_id, relation_type);
CREATE INDEX IF NOT EXISTS idx_observations_ns_status
    ON observations(namespace_id, status);

-- Rebuildable FTS5 full-text indexes
CREATE VIRTUAL TABLE IF NOT EXISTS claims_fts USING fts5(
    claim_id UNINDEXED,
    namespace_id UNINDEXED,
    subject_name,
    predicate,
    object_value,
    statement,
    tokenize='unicode61'
);

CREATE VIRTUAL TABLE IF NOT EXISTS entities_fts USING fts5(
    entity_id UNINDEXED,
    namespace_id UNINDEXED,
    canonical_name,
    aliases,
    description,
    tokenize='unicode61'
);

-- Fallback vector storage (used only when sqlite-vec extension is unavailable)
CREATE TABLE IF NOT EXISTS claim_embeddings_fallback (
    claim_id     TEXT PRIMARY KEY,
    namespace_id TEXT NOT NULL,
    vector_json  TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS entity_embeddings_fallback (
    entity_id    TEXT PRIMARY KEY,
    namespace_id TEXT NOT NULL,
    vector_json  TEXT NOT NULL
);
