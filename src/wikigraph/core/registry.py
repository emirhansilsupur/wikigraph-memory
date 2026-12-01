"""Predicate Registry, canonical scope hashing, alias normalization, and Scoped Source Authority."""

from __future__ import annotations

import hashlib
import json
import re
import unicodedata

from wikigraph.core.models import (
    AuthorityRule,
    Cardinality,
    DomainCategory,
    PredicateSpec,
    SourceType,
)

# Built-in v1 Software Engineering Predicate Registry (ARCHITECTURE.md Section 6)
BUILTIN_PREDICATES: tuple[dict[str, object], ...] = (
    {
        "id": "pred_builtin_primary_database",
        "predicate": "primary_database",
        "cardinality": "single",
        "domain_category": "architecture_decision",
        "value_type": "entity",
        "qualifier_keys": ["service", "component", "env"],
        "description": "Primary persistent database selected for a project, service, or environment.",
    },
    {
        "id": "pred_builtin_deployment_platform",
        "predicate": "deployment_platform",
        "cardinality": "single",
        "domain_category": "runtime_behavior",
        "value_type": "entity",
        "qualifier_keys": ["service", "env"],
        "description": "Target runtime / hosting platform where a service is deployed.",
    },
    {
        "id": "pred_builtin_architecture_style",
        "predicate": "architecture_style",
        "cardinality": "single",
        "domain_category": "architecture_decision",
        "value_type": "literal",
        "qualifier_keys": ["service", "component"],
        "description": "High-level architectural pattern (e.g., monolith, microservices, event-driven).",
    },
    {
        "id": "pred_builtin_owner",
        "predicate": "owner",
        "cardinality": "single",
        "domain_category": "general",
        "value_type": "entity",
        "qualifier_keys": ["service", "component"],
        "description": "Primary responsible person or team for a project, service, or component.",
    },
    {
        "id": "pred_builtin_target_release_date",
        "predicate": "target_release_date",
        "cardinality": "single",
        "domain_category": "project_schedule",
        "value_type": "literal",
        "qualifier_keys": ["milestone", "release"],
        "description": "Planned delivery/release date for a milestone or version.",
    },
    {
        "id": "pred_builtin_auth_mechanism",
        "predicate": "auth_mechanism",
        "cardinality": "single",
        "domain_category": "architecture_decision",
        "value_type": "entity",
        "qualifier_keys": ["service", "surface"],
        "description": "Authentication/authorization scheme for a service or API surface.",
    },
    {
        "id": "pred_builtin_api_protocol",
        "predicate": "api_protocol",
        "cardinality": "single",
        "domain_category": "runtime_behavior",
        "value_type": "literal",
        "qualifier_keys": ["service", "endpoint_group"],
        "description": "API transport/protocol (e.g., REST, gRPC, GraphQL, MCP).",
    },
    {
        "id": "pred_builtin_uses_library",
        "predicate": "uses_library",
        "cardinality": "multi",
        "domain_category": "runtime_behavior",
        "value_type": "entity",
        "qualifier_keys": ["service", "component"],
        "description": "Library, framework, or SDK used by a project or component.",
    },
    {
        "id": "pred_builtin_depends_on",
        "predicate": "depends_on",
        "cardinality": "multi",
        "domain_category": "runtime_behavior",
        "value_type": "entity",
        "qualifier_keys": ["service", "component"],
        "description": "Runtime or build dependency on another service, library, or system.",
    },
    {
        "id": "pred_builtin_supports_integration",
        "predicate": "supports_integration",
        "cardinality": "multi",
        "domain_category": "general",
        "value_type": "entity",
        "qualifier_keys": ["service"],
        "description": "External integration, adapter, or third-party product supported.",
    },
    {
        "id": "pred_builtin_deprecated_by",
        "predicate": "deprecated_by",
        "cardinality": "single",
        "domain_category": "architecture_decision",
        "value_type": "entity",
        "qualifier_keys": ["component"],
        "description": "Replacement technology, API, or component deprecating the subject.",
    },
)

# Built-in v1 Scoped Source Authority Matrix (ARCHITECTURE.md Section 7.1)
BUILTIN_AUTHORITY_MATRIX: dict[DomainCategory, dict[SourceType, int]] = {
    "runtime_behavior": {
        "code_doc": 95,
        "accepted_adr": 80,
        "readme": 75,
        "meeting_note": 50,
        "rfc_draft": 40,
        "agent_note": 25,
    },
    "architecture_decision": {
        "accepted_adr": 95,
        "code_doc": 80,
        "readme": 70,
        "meeting_note": 60,
        "rfc_draft": 45,
        "agent_note": 25,
    },
    "project_schedule": {
        "meeting_note": 85,
        "readme": 85,
        "accepted_adr": 70,
        "rfc_draft": 50,
        "code_doc": 40,
        "agent_note": 25,
    },
    "general": {
        "accepted_adr": 90,
        "code_doc": 85,
        "readme": 80,
        "meeting_note": 65,
        "rfc_draft": 45,
        "agent_note": 25,
    },
}

_RE_NON_ALNUM = re.compile(r"[^\w]+", flags=re.UNICODE)
_RE_UNDERSCORE_RUN = re.compile(r"_+")
_RE_WHITESPACE = re.compile(r"\s+")


def normalize_predicate(predicate: str) -> str:
    """Normalize a predicate name to canonical snake_case."""
    text = unicodedata.normalize("NFKC", predicate).strip().lower()
    text = _RE_NON_ALNUM.sub("_", text)
    text = _RE_UNDERSCORE_RUN.sub("_", text).strip("_")
    return text or "related_to"


def normalize_alias(alias: str) -> str:
    """Normalize an entity name or alias (lowercase, punctuation-normalized, collapsed spaces)."""
    text = unicodedata.normalize("NFKC", alias).strip().lower()
    text = re.sub(r"[\-_./\\:]+", " ", text)
    text = re.sub(r"[^\w\s]+", "", text, flags=re.UNICODE)
    text = _RE_WHITESPACE.sub(" ", text).strip()
    return text


def compact_alias_key(alias: str) -> str:
    """Strip all whitespace from normalized alias (helps match 'AuthService' vs 'auth-service')."""
    return normalize_alias(alias).replace(" ", "")


def normalize_qualifiers(qualifiers: dict[str, str] | None) -> dict[str, str]:
    """Normalize qualifier keys and values deterministically, omitting empty entries."""
    if not qualifiers:
        return {}
    normalized: dict[str, str] = {}
    for raw_k, raw_v in qualifiers.items():
        k = normalize_predicate(str(raw_k))
        v = normalize_alias(str(raw_v))
        if k and v:
            normalized[k] = v
    return dict(sorted(normalized.items()))


def compute_canonical_scope_key(
    namespace_id: str,
    subject_entity_id: str,
    predicate: str,
    qualifiers: dict[str, str] | None = None,
) -> str:
    """Compute deterministic SHA-256 scope key for cardinality & conflict isolation (INV-4)."""
    canonical_pred = normalize_predicate(predicate)
    canonical_quals = normalize_qualifiers(qualifiers)
    payload = json.dumps(
        [namespace_id, subject_entity_id, canonical_pred, canonical_quals],
        separators=(",", ":"),
        sort_keys=True,
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def default_predicate_specs() -> list[PredicateSpec]:
    """Return built-in global PredicateSpec objects for seeding SQLite."""
    specs: list[PredicateSpec] = []
    for item in BUILTIN_PREDICATES:
        specs.append(
            PredicateSpec(
                id=str(item["id"]),
                namespace_id=None,
                predicate=str(item["predicate"]),
                cardinality=item["cardinality"],  # type: ignore[arg-type]
                domain_category=item["domain_category"],  # type: ignore[arg-type]
                value_type=item["value_type"],  # type: ignore[arg-type]
                qualifier_keys=list(item["qualifier_keys"]),  # type: ignore[arg-type]
                description=str(item["description"]),
                is_builtin=True,
            )
        )
    return specs


def default_authority_rules() -> list[AuthorityRule]:
    """Return built-in global AuthorityRule objects for seeding SQLite."""
    rules: list[AuthorityRule] = []
    for domain_cat, mapping in BUILTIN_AUTHORITY_MATRIX.items():
        for src_type, weight in mapping.items():
            rules.append(
                AuthorityRule(
                    id=f"auth_builtin_{domain_cat}_{src_type}",
                    namespace_id=None,
                    domain_category=domain_cat,
                    source_type=src_type,
                    authority_weight=weight,
                )
            )
    return rules


def fallback_predicate_spec(predicate: str) -> PredicateSpec:
    """Fallback for unregistered predicates: safe multi-valued default (INV-4)."""
    canonical = normalize_predicate(predicate)
    return PredicateSpec(
        id=f"pred_unregistered_{canonical}",
        namespace_id=None,
        predicate=canonical,
        cardinality="multi",
        domain_category="general",
        value_type="any",
        qualifier_keys=[],
        description="Unregistered predicate (safe multi-valued default).",
        is_builtin=False,
    )


def fallback_authority_weight(domain_category: DomainCategory, source_type: SourceType) -> int:
    """Return default authority weight when no DB override is found."""
    return BUILTIN_AUTHORITY_MATRIX.get(domain_category, BUILTIN_AUTHORITY_MATRIX["general"]).get(
        source_type, 50
    )


def resolve_cardinality(spec: PredicateSpec | None) -> Cardinality:
    return spec.cardinality if spec is not None else "multi"
