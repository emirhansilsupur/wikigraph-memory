"""Core Pydantic v2 domain, temporal, pipeline, and API models for WikiGraph."""

from __future__ import annotations

import secrets
import time
from typing import Any, Literal

from pydantic import BaseModel, Field, model_validator

# --- Canonical Enum / Literal Types ---

SourceType = Literal[
    "accepted_adr",
    "rfc_draft",
    "code_doc",
    "readme",
    "meeting_note",
    "agent_note",
]

DomainCategory = Literal[
    "architecture_decision",
    "runtime_behavior",
    "project_schedule",
    "general",
]

SourceStatus = Literal["active", "redacted", "tombstoned"]
AliasType = Literal["exact", "acronym", "email", "handle", "mention"]
Cardinality = Literal["single", "multi"]
ValueType = Literal["entity", "literal", "any"]
ClaimKind = Literal["direct", "inferred"]
ClaimStatus = Literal["active", "superseded", "disputed", "retracted", "tombstoned"]
ObservationStatus = Literal["pending", "promoted", "rejected", "expired"]
TemporalPrecision = Literal["exact", "day", "month", "quarter", "year", "unknown"]
OverlapMode = Literal["strict", "plausible"]
TemporalCertainty = Literal["certain", "plausible", "observed_only"]
SupportRole = Literal["primary", "corroborating", "derived_input", "contradicting"]
RelationType = Literal["SUPERSEDES", "REFINES", "CORROBORATES", "DERIVED_FROM", "CONFLICTS_WITH"]
ConflictType = Literal[
    "value_contradiction",
    "temporal_overlap",
    "authority_clash",
    "inference_clash",
]
ConflictStatus = Literal["open", "proposed", "resolved", "dismissed"]
ConflictClaimRole = Literal["contender", "winner", "superseded", "context"]
Severity = Literal["low", "medium", "high"]
ActorType = Literal["system", "agent", "human"]
Completeness = Literal["sufficient", "partial", "insufficient"]
RelationAction = Literal["CORROBORATE", "REFINE", "COEXIST", "SUPERSEDE", "CONFLICT"]
ResolutionAction = Literal["accept_winner", "coexist_refine", "retract_all", "dismiss"]


def generate_id(prefix: str) -> str:
    """Generate a lexicographically sortable prefixed identifier."""
    ts_ms = int(time.time() * 1000)
    rand = secrets.token_hex(6)
    return f"{prefix}_{ts_ms:012x}{rand}"


# --- Temporal Models ---


class FuzzyTimeBound(BaseModel):
    """Half-open interval [normalized_start, normalized_end) with explicit precision (INV-3)."""

    raw_expression: str | None = None
    normalized_start: str | None = None
    normalized_end: str | None = None
    precision: TemporalPrecision = "unknown"

    @property
    def is_known(self) -> bool:
        return self.normalized_start is not None and self.precision != "unknown"

    def to_view(self) -> dict[str, Any] | None:
        if not self.is_known and self.raw_expression is None:
            return None
        return {
            "raw": self.raw_expression,
            "start": self.normalized_start,
            "end": self.normalized_end,
            "precision": self.precision,
        }


# --- Persistent Domain Models ---


class Namespace(BaseModel):
    id: str
    slug: str
    name: str
    config: dict[str, Any] = Field(default_factory=dict)
    created_at: str


class Source(BaseModel):
    id: str
    namespace_id: str
    uri: str
    title: str
    source_type: SourceType
    domain_category: DomainCategory = "general"
    writer_agent_id: str | None = None
    status: SourceStatus = "active"
    created_at: str


class SourceVersion(BaseModel):
    id: str
    source_id: str
    version_no: int
    content_hash: str
    raw_content: str | None = None
    metadata: dict[str, Any] = Field(default_factory=dict)
    source_created_at: str | None = None
    recorded_at: str
    is_redacted: bool = False
    redaction_reason: str | None = None
    redacted_at: str | None = None


class EvidenceSpan(BaseModel):
    id: str
    source_version_id: str
    char_start: int
    char_end: int
    line_start: int | None = None
    line_end: int | None = None
    excerpt: str
    excerpt_hash: str
    is_redacted: bool = False
    recorded_at: str


class Entity(BaseModel):
    id: str
    namespace_id: str
    canonical_name: str
    entity_type: str
    description: str = ""
    merged_into_entity_id: str | None = None
    created_at: str
    updated_at: str


class EntityAlias(BaseModel):
    id: str
    namespace_id: str
    entity_id: str
    alias: str
    normalized_alias: str
    alias_type: AliasType = "mention"
    confidence: float = 1.0
    source_version_id: str | None = None


class PredicateSpec(BaseModel):
    id: str
    namespace_id: str | None = None
    predicate: str
    cardinality: Cardinality
    domain_category: DomainCategory = "general"
    value_type: ValueType = "any"
    qualifier_keys: list[str] = Field(default_factory=list)
    description: str = ""
    is_builtin: bool = False


class AuthorityRule(BaseModel):
    id: str
    namespace_id: str | None = None
    domain_category: DomainCategory
    source_type: SourceType
    authority_weight: int = Field(ge=0, le=100)


class Observation(BaseModel):
    id: str
    namespace_id: str
    source_version_id: str | None = None
    writer_agent_id: str | None = None
    subject_text: str
    subject_entity_id: str | None = None
    predicate: str
    object_text: str
    statement: str
    qualifiers: dict[str, str] = Field(default_factory=dict)
    temporal: dict[str, Any] = Field(default_factory=dict)
    status: ObservationStatus = "pending"
    promoted_claim_id: str | None = None
    confidence: float = Field(default=0.5, ge=0.0, le=1.0)
    recorded_at: str


class Claim(BaseModel):
    id: str
    namespace_id: str
    kind: ClaimKind
    subject_entity_id: str
    predicate: str
    object_entity_id: str | None = None
    object_literal: str | None = None
    qualifiers: dict[str, str] = Field(default_factory=dict)
    canonical_scope_key: str
    statement: str
    domain_category: DomainCategory = "general"
    created_at: str

    @model_validator(mode="after")
    def _ensure_object(self) -> Claim:
        if self.object_entity_id is None and self.object_literal is None:
            raise ValueError("Claim must specify either object_entity_id or object_literal")
        return self


class ClaimVersion(BaseModel):
    id: str
    claim_id: str
    version_no: int
    status: ClaimStatus
    confidence: float = Field(ge=0.0, le=1.0)
    valid_from: FuzzyTimeBound = Field(default_factory=FuzzyTimeBound)
    valid_until: FuzzyTimeBound = Field(default_factory=FuzzyTimeBound)
    observed_at: str | None = None
    system_from: str
    system_until: str | None = None
    change_event_id: str | None = None


class ClaimEvidence(BaseModel):
    id: str
    claim_id: str
    evidence_span_id: str
    support_role: SupportRole
    extraction_confidence: float = 1.0
    extractor_model: str
    recorded_at: str


class ClaimRelation(BaseModel):
    id: str
    namespace_id: str
    from_claim_id: str
    to_claim_id: str
    relation_type: RelationType
    rationale: str = ""
    recorded_by: str
    recorded_at: str


class ClaimEvent(BaseModel):
    id: str
    namespace_id: str
    claim_id: str | None = None
    event_type: str
    actor_type: ActorType
    actor_id: str
    source_version_id: str | None = None
    payload: dict[str, Any] = Field(default_factory=dict)
    recorded_at: str


class ConflictClaim(BaseModel):
    conflict_id: str
    claim_id: str
    role: ConflictClaimRole = "contender"


class Conflict(BaseModel):
    id: str
    namespace_id: str
    canonical_scope_key: str
    conflict_type: ConflictType
    status: ConflictStatus = "open"
    severity: Severity = "medium"
    summary: str
    proposed_resolution: dict[str, Any] | None = None
    proposed_by: str | None = None
    resolved_by: str | None = None
    resolution_note: str | None = None
    opened_at: str
    resolved_at: str | None = None
    claim_ids: list[str] = Field(default_factory=list)


# --- Pipeline & LLM Protocol DTOs ---


class SourceChunk(BaseModel):
    index: int
    text: str
    char_start: int
    char_end: int
    line_start: int
    line_end: int
    heading: str | None = None


class ExtractionHints(BaseModel):
    namespace: str
    source_type: SourceType
    domain_category: DomainCategory
    source_created_at: str | None = None
    known_predicates: list[str] = Field(default_factory=list)
    known_entities: list[str] = Field(default_factory=list)


class CandidateEntity(BaseModel):
    name: str
    entity_type: str = "concept"
    aliases: list[str] = Field(default_factory=list)
    description: str = ""


class CandidateClaim(BaseModel):
    subject: str
    predicate: str
    object_value: str
    object_is_entity: bool = True
    object_entity_type: str = "concept"
    qualifiers: dict[str, str] = Field(default_factory=dict)
    statement: str
    domain_category: DomainCategory | None = None
    raw_valid_from: str | None = None
    raw_valid_until: str | None = None
    verbatim_quote: str = ""
    confidence: float = Field(default=0.9, ge=0.0, le=1.0)
    kind: ClaimKind = "direct"
    derived_from_statements: list[str] = Field(default_factory=list)


class CandidateObservation(BaseModel):
    subject: str
    predicate: str
    object_value: str
    statement: str
    qualifiers: dict[str, str] = Field(default_factory=dict)
    raw_valid_from: str | None = None
    raw_valid_until: str | None = None
    confidence: float = Field(default=0.5, ge=0.0, le=1.0)


class ExtractionResult(BaseModel):
    entities: list[CandidateEntity] = Field(default_factory=list)
    claims: list[CandidateClaim] = Field(default_factory=list)
    observations: list[CandidateObservation] = Field(default_factory=list)


class EntityMention(BaseModel):
    name: str
    entity_type: str = "concept"
    aliases: list[str] = Field(default_factory=list)
    context: str = ""


class ResolutionDecision(BaseModel):
    matched_entity_id: str | None = None
    canonical_name: str
    confidence: float = Field(default=1.0, ge=0.0, le=1.0)
    rationale: str = ""


class ClaimContext(BaseModel):
    claim_id: str
    subject_name: str
    predicate: str
    object_value: str
    qualifiers: dict[str, str] = Field(default_factory=dict)
    statement: str
    status: ClaimStatus
    authority_weight: int
    valid_from: FuzzyTimeBound = Field(default_factory=FuzzyTimeBound)
    valid_until: FuzzyTimeBound = Field(default_factory=FuzzyTimeBound)
    observed_at: str | None = None


class RelationDecision(BaseModel):
    action: RelationAction
    target_claim_id: str | None = None
    conflict_type: ConflictType | None = None
    severity: Severity = "medium"
    rationale: str = ""


# --- API & Query Response DTOs (Section 8.2 Contract) ---


class AsOfView(BaseModel):
    valid_at: str
    known_at: str
    overlap_mode: OverlapMode = "plausible"


class SubjectRefView(BaseModel):
    entity_id: str
    canonical_name: str


class ObjectRefView(BaseModel):
    entity_id: str | None = None
    value: str


class TemporalView(BaseModel):
    valid_from: dict[str, Any] | None = None
    valid_until: dict[str, Any] | None = None
    observed_at: str | None = None
    certainty: TemporalCertainty


class ClaimEvidenceView(BaseModel):
    evidence_span_id: str
    source_id: str
    source_version_id: str
    source_type: SourceType
    uri: str
    excerpt: str
    support_role: SupportRole = "primary"
    char_start: int = 0
    char_end: int = 0
    line_start: int | None = None
    line_end: int | None = None


class ClaimView(BaseModel):
    claim_id: str
    kind: ClaimKind
    subject: SubjectRefView
    predicate: str
    object: ObjectRefView
    qualifiers: dict[str, str] = Field(default_factory=dict)
    statement: str
    status: ClaimStatus
    confidence: float
    temporal: TemporalView
    evidence: list[ClaimEvidenceView] = Field(default_factory=list)
    derived_from_claim_ids: list[str] = Field(default_factory=list)


class ConflictView(BaseModel):
    conflict_id: str
    status: ConflictStatus
    conflict_type: ConflictType
    severity: Severity
    summary: str
    claim_ids: list[str] = Field(default_factory=list)
    proposed_resolution: dict[str, Any] | None = None
    proposed_by: str | None = None


class ObservationView(BaseModel):
    observation_id: str
    subject_text: str
    predicate: str
    object_text: str
    statement: str
    qualifiers: dict[str, str] = Field(default_factory=dict)
    status: ObservationStatus
    confidence: float
    writer_agent_id: str | None = None
    recorded_at: str


class EpistemicSignals(BaseModel):
    matched_claim_count: int
    direct_evidence_ratio: float
    open_conflict_count: int
    disputed_claim_count: int
    unpromoted_observation_count: int
    stale_warning: bool


class EpistemicSummary(BaseModel):
    completeness: Completeness
    signals: EpistemicSignals


class SourceSummaryView(BaseModel):
    source_id: str
    uri: str
    source_type: SourceType


class QueryResponse(BaseModel):
    namespace: str
    as_of: AsOfView
    claims: list[ClaimView] = Field(default_factory=list)
    conflicts: list[ConflictView] = Field(default_factory=list)
    observations: list[ObservationView] = Field(default_factory=list)
    epistemic_summary: EpistemicSummary
    sources: list[SourceSummaryView] = Field(default_factory=list)


class TraceClaimResponse(BaseModel):
    claim: Claim
    current_version: ClaimVersion
    version_history: list[ClaimVersion] = Field(default_factory=list)
    evidence: list[ClaimEvidenceView] = Field(default_factory=list)
    derived_from_claim_ids: list[str] = Field(default_factory=list)
    dependent_claim_ids: list[str] = Field(default_factory=list)
    relations: list[ClaimRelation] = Field(default_factory=list)
    events: list[ClaimEvent] = Field(default_factory=list)


class EntityHistoryEntry(BaseModel):
    claim_id: str
    predicate: str
    object: ObjectRefView
    qualifiers: dict[str, str] = Field(default_factory=dict)
    statement: str
    status: ClaimStatus
    confidence: float
    valid_from: FuzzyTimeBound = Field(default_factory=FuzzyTimeBound)
    valid_until: FuzzyTimeBound = Field(default_factory=FuzzyTimeBound)
    observed_at: str | None = None
    system_from: str
    superseded_by_claim_id: str | None = None
    supersedes_claim_id: str | None = None
    evidence_count: int = 0


class EntityHistoryResponse(BaseModel):
    namespace: str
    entity: Entity
    aliases: list[str] = Field(default_factory=list)
    timeline: list[EntityHistoryEntry] = Field(default_factory=list)
    conflicts: list[ConflictView] = Field(default_factory=list)


class IngestResult(BaseModel):
    namespace: str
    source_id: str
    source_version_id: str
    version_no: int
    skipped_duplicate: bool = False
    created_claim_ids: list[str] = Field(default_factory=list)
    corroborated_claim_ids: list[str] = Field(default_factory=list)
    superseded_claim_ids: list[str] = Field(default_factory=list)
    opened_conflict_ids: list[str] = Field(default_factory=list)
    created_observation_ids: list[str] = Field(default_factory=list)
    grounding_failures: list[str] = Field(default_factory=list)
    unregistered_predicates: list[str] = Field(default_factory=list)


class RedactionResult(BaseModel):
    source_version_id: str
    redacted_span_count: int
    surviving_claim_ids: list[str] = Field(default_factory=list)
    tombstoned_claim_ids: list[str] = Field(default_factory=list)
    cascaded_inferred_claim_ids: list[str] = Field(default_factory=list)


class ResolutionProposal(BaseModel):
    action: ResolutionAction
    winner_claim_id: str | None = None
    rationale: str = ""
    proposed_by: str = "agent"


class ResolutionResult(BaseModel):
    conflict_id: str
    status: ConflictStatus
    winner_claim_id: str | None = None
    superseded_claim_ids: list[str] = Field(default_factory=list)
    retracted_claim_ids: list[str] = Field(default_factory=list)
    active_claim_ids: list[str] = Field(default_factory=list)


class ConflictListResponse(BaseModel):
    namespace: str
    conflicts: list[ConflictView] = Field(default_factory=list)
    total: int = 0


class WikiExportResult(BaseModel):
    namespace: str
    output_dir: str
    known_at: str | None = None
    incremental: bool = True
    entity_count: int = 0
    claim_count: int = 0
    conflict_count: int = 0
    written_files: list[str] = Field(default_factory=list)
    skipped_files: list[str] = Field(default_factory=list)
    deleted_files: list[str] = Field(default_factory=list)
    preserved_human_note_files: list[str] = Field(default_factory=list)
