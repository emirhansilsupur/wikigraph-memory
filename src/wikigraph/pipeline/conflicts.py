"""Scoped epistemic relation & contradiction classifier (INV-4 & INV-7)."""

from __future__ import annotations

from dataclasses import dataclass

from wikigraph.core.models import (
    Claim,
    ClaimVersion,
    ConflictType,
    FuzzyTimeBound,
    PredicateSpec,
    RelationAction,
    Severity,
)
from wikigraph.core.registry import normalize_alias
from wikigraph.core.store import MemoryStore
from wikigraph.core.temporal import is_strictly_newer, temporal_intervals_overlap


@dataclass(frozen=True)
class ScopedClassification:
    action: RelationAction
    target_claim_id: str | None = None
    conflict_type: ConflictType | None = None
    severity: Severity = "medium"
    rationale: str = ""


def _values_equivalent(
    store: MemoryStore,
    new_object_entity_id: str | None,
    new_object_literal: str | None,
    existing: Claim,
) -> bool:
    if new_object_entity_id is not None and existing.object_entity_id is not None:
        return new_object_entity_id == existing.object_entity_id

    new_text = new_object_literal
    if new_text is None and new_object_entity_id is not None:
        ent = store.get_entity(new_object_entity_id)
        new_text = ent.canonical_name if ent else ""

    old_text = existing.object_literal
    if old_text is None and existing.object_entity_id is not None:
        ent = store.get_entity(existing.object_entity_id)
        old_text = ent.canonical_name if ent else ""

    return normalize_alias(new_text or "") == normalize_alias(old_text or "")


def _is_qualifier_refinement(
    new_quals: dict[str, str],
    old_quals: dict[str, str],
) -> bool:
    """Return True if `new_quals` strictly narrows `old_quals` without contradicting any key."""
    if len(new_quals) <= len(old_quals):
        return False
    return all(new_quals.get(k) == v for k, v in old_quals.items())


def classify_against_existing(
    store: MemoryStore,
    predicate_spec: PredicateSpec,
    new_scope_key: str,
    new_qualifiers: dict[str, str],
    new_object_entity_id: str | None,
    new_object_literal: str | None,
    new_valid_from: FuzzyTimeBound,
    new_valid_until: FuzzyTimeBound,
    new_source_created_at: str | None,
    new_authority: int,
    candidates: list[tuple[Claim, ClaimVersion]],
) -> list[ScopedClassification]:
    """Classify a verified candidate claim against scoped existing claims.

    Implements the deterministic decision matrix from ARCHITECTURE.md Section 6 & 7.1:
      - Same scope + same value           -> CORROBORATE
      - Different scope (strictly narrower) -> REFINE (both active)
      - Different scope (disjoint)        -> COEXIST (both active)
      - Multi-valued predicate, diff val  -> COEXIST (both active)
      - Single-valued, same scope, diff val:
          * Lower authority newer source  -> CONFLICT (authority_clash, INV-7)
          * Higher authority (not older)  -> SUPERSEDE
          * Equal authority & strictly newer valid_time -> SUPERSEDE
          * Otherwise (overlapping/ambiguous dates or undated clash) -> CONFLICT
    """
    if not candidates:
        return [ScopedClassification(action="COEXIST", rationale="No existing claims on subject+predicate.")]

    decisions: list[ScopedClassification] = []

    for existing_claim, existing_ver in candidates:
        same_scope = existing_claim.canonical_scope_key == new_scope_key
        same_val = _values_equivalent(
            store, new_object_entity_id, new_object_literal, existing_claim
        )

        # Case 1: Identical scope & identical value -> CORROBORATE
        if same_scope and same_val:
            return [
                ScopedClassification(
                    action="CORROBORATE",
                    target_claim_id=existing_claim.id,
                    rationale="Same scoped subject, predicate, and value; attaching corroborating evidence.",
                )
            ]

        # Case 2: Different scope (distinct qualifiers) -> REFINE or COEXIST (never a false conflict!)
        if not same_scope:
            if _is_qualifier_refinement(new_qualifiers, existing_claim.qualifiers):
                decisions.append(
                    ScopedClassification(
                        action="REFINE",
                        target_claim_id=existing_claim.id,
                        rationale=(
                            f"Narrower qualifier scope {new_qualifiers} refines "
                            f"{existing_claim.qualifiers}."
                        ),
                    )
                )
            else:
                decisions.append(
                    ScopedClassification(
                        action="COEXIST",
                        target_claim_id=existing_claim.id,
                        rationale=(
                            f"Disjoint qualifier scopes ({new_qualifiers} vs "
                            f"{existing_claim.qualifiers}) coexist without conflict."
                        ),
                    )
                )
            continue

        # Case 3: Same scope, different value, multi-valued predicate -> COEXIST
        if predicate_spec.cardinality == "multi":
            decisions.append(
                ScopedClassification(
                    action="COEXIST",
                    target_claim_id=existing_claim.id,
                    rationale=f"Predicate '{predicate_spec.predicate}' is multi-valued.",
                )
            )
            continue

        # Case 4: Same scope, different value, single-valued predicate -> Authority x Time check
        old_authority = store.get_claim_effective_authority(existing_claim.id)
        new_is_newer = is_strictly_newer(
            new_from=new_valid_from,
            new_source_created_at=new_source_created_at,
            old_from=existing_ver.valid_from,
            old_observed_at=existing_ver.observed_at,
        )
        old_is_newer = is_strictly_newer(
            new_from=existing_ver.valid_from,
            new_source_created_at=existing_ver.observed_at,
            old_from=new_valid_from,
            old_observed_at=new_source_created_at,
        )

        # Non-overlapping historical windows (e.g. a past closed period vs a distinct future period)
        if not temporal_intervals_overlap(
            new_valid_from, new_valid_until, existing_ver.valid_from, existing_ver.valid_until
        ):
            decisions.append(
                ScopedClassification(
                    action="COEXIST",
                    target_claim_id=existing_claim.id,
                    rationale="Valid-time intervals are strictly disjoint.",
                )
            )
            continue

        # INV-7: Lower-authority source CANNOT silently supersede higher-authority claim
        if new_authority < old_authority:
            diff = old_authority - new_authority
            severity: Severity = "high" if diff >= 30 else "medium"
            decisions.append(
                ScopedClassification(
                    action="CONFLICT",
                    target_claim_id=existing_claim.id,
                    conflict_type="authority_clash",
                    severity=severity,
                    rationale=(
                        f"Lower-authority source (weight={new_authority}) contradicts "
                        f"existing higher-authority claim (weight={old_authority}); "
                        "auto-supersede blocked by INV-7."
                    ),
                )
            )
            continue

        # Higher authority (and not strictly older than existing) -> SUPERSEDE
        if new_authority > old_authority and not old_is_newer:
            decisions.append(
                ScopedClassification(
                    action="SUPERSEDE",
                    target_claim_id=existing_claim.id,
                    rationale=(
                        f"Higher-authority source (weight={new_authority} > {old_authority}) "
                        "supersedes existing claim."
                    ),
                )
            )
            continue

        # Equal authority & provably strictly newer real-world valid_time -> SUPERSEDE
        if new_authority == old_authority and new_is_newer:
            decisions.append(
                ScopedClassification(
                    action="SUPERSEDE",
                    target_claim_id=existing_claim.id,
                    rationale=(
                        f"Equal-authority source (weight={new_authority}) with strictly newer "
                        "valid time supersedes existing claim."
                    ),
                )
            )
            continue

        # Otherwise: equal authority with overlapping/fuzzy/ambiguous timing, or older doc clash
        has_fuzzy_overlap = (
            (new_valid_from.is_known and new_valid_from.precision not in ("exact", "day"))
            or (
                existing_ver.valid_from.is_known
                and existing_ver.valid_from.precision not in ("exact", "day")
            )
        )
        ctype: ConflictType = "temporal_overlap" if has_fuzzy_overlap else "value_contradiction"
        decisions.append(
            ScopedClassification(
                action="CONFLICT",
                target_claim_id=existing_claim.id,
                conflict_type=ctype,
                severity="medium",
                rationale=(
                    "Single-valued predicate has conflicting values in the same scope "
                    "without a provably newer authorized supersession."
                ),
            )
        )

    return decisions
