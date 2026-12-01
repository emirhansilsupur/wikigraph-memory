"""Integration tests verifying all 7 architectural invariants (INV-1 through INV-7)."""

from __future__ import annotations

import pytest

from wikigraph.core.engine import MemoryEngine
from wikigraph.core.graph import supersession_chain
from wikigraph.core.models import (
    CandidateClaim,
    CandidateEntity,
    ExtractionResult,
    ResolutionProposal,
)
from wikigraph.core.temporal import normalize_timestamp
from wikigraph.llm.base import ScriptedLLMProvider


def test_inv1_store_rejects_ungrounded_direct_and_inferred_claims() -> None:
    with MemoryEngine() as engine:
        ns = engine.store.ensure_namespace("demo")
        subj = engine.store.create_entity(ns.id, "WikiGraph", "project")
        obj = engine.store.create_entity(ns.id, "SQLite", "technology")

        with pytest.raises(ValueError, match="INV-1"):
            engine.store.create_claim(
                namespace_id=ns.id,
                kind="direct",
                subject_entity_id=subj.id,
                predicate="primary_database",
                object_entity_id=obj.id,
                statement="WikiGraph uses SQLite.",
                evidence_span_ids=[],
            )

        with pytest.raises(ValueError, match="INV-1"):
            engine.store.create_claim(
                namespace_id=ns.id,
                kind="inferred",
                subject_entity_id=subj.id,
                predicate="primary_database",
                object_entity_id=obj.id,
                statement="WikiGraph likely uses SQLite.",
                evidence_span_ids=[],
                derived_from_claim_ids=[],
            )


@pytest.mark.asyncio
async def test_inv2_bitemporal_backfill_valid_vs_known_axes() -> None:
    """Section 4.1 backfill scenario: Mar 1 decision ingested on Mar 15."""
    llm = ScriptedLLMProvider(
        responses_by_substring={
            "adopted MongoDB": ExtractionResult(
                entities=[
                    CandidateEntity(name="AlphaApp", entity_type="project"),
                    CandidateEntity(name="MongoDB", entity_type="technology"),
                ],
                claims=[
                    CandidateClaim(
                        subject="AlphaApp",
                        predicate="primary_database",
                        object_value="MongoDB",
                        object_entity_type="technology",
                        statement="AlphaApp uses MongoDB as primary database.",
                        domain_category="architecture_decision",
                        raw_valid_from="2026-01-10",
                        verbatim_quote="On 2026-01-10, AlphaApp adopted MongoDB as its primary database.",
                    )
                ],
            ),
            "migrated to PostgreSQL": ExtractionResult(
                entities=[
                    CandidateEntity(name="AlphaApp", entity_type="project"),
                    CandidateEntity(name="PostgreSQL", entity_type="technology"),
                ],
                claims=[
                    CandidateClaim(
                        subject="AlphaApp",
                        predicate="primary_database",
                        object_value="PostgreSQL",
                        object_entity_type="technology",
                        statement="AlphaApp uses PostgreSQL as primary database.",
                        domain_category="architecture_decision",
                        raw_valid_from="2026-03-01",
                        verbatim_quote="Effective 2026-03-01, AlphaApp migrated to PostgreSQL as its primary database.",
                    )
                ],
            ),
        }
    )

    with MemoryEngine(llm=llm) as engine:
        r1 = await engine.ingest_source(
            namespace="alpha",
            uri="docs/adr/001.md",
            title="ADR-001",
            raw_content="On 2026-01-10, AlphaApp adopted MongoDB as its primary database.",
            source_type="accepted_adr",
            domain_category="architecture_decision",
            source_created_at="2026-01-10",
            recorded_at="2026-01-10T10:00:00Z",
        )
        r2 = await engine.ingest_source(
            namespace="alpha",
            uri="docs/adr/005.md",
            title="ADR-005",
            raw_content="Effective 2026-03-01, AlphaApp migrated to PostgreSQL as its primary database.",
            source_type="accepted_adr",
            domain_category="architecture_decision",
            source_created_at="2026-03-01",
            recorded_at="2026-03-15T10:00:00Z",
        )
        assert r1.created_claim_ids[0] in r2.superseded_claim_ids

        # Query A: What was REALLY true on Mar 10 (as known on Mar 20)? -> PostgreSQL
        qa = await engine.query_as_of(
            namespace="alpha",
            query="primary database",
            valid_at="2026-03-10",
            known_at="2026-03-20T00:00:00Z",
        )
        assert [c.object.value for c in qa.claims] == ["PostgreSQL"]
        assert qa.claims[0].temporal.certainty == "certain"

        # Query B: What did the SYSTEM know on Mar 10 about Mar 10? -> MongoDB
        qb = await engine.query_as_of(
            namespace="alpha",
            query="primary database",
            valid_at="2026-03-10",
            known_at="2026-03-10T12:00:00Z",
        )
        assert [c.object.value for c in qb.claims] == ["MongoDB"]
        assert qb.claims[0].status == "active"

        # Query C: What was true on Feb 15 (as known on Mar 20)? -> MongoDB
        qc = await engine.query_as_of(
            namespace="alpha",
            query="primary database",
            valid_at="2026-02-15",
            known_at="2026-03-20T00:00:00Z",
        )
        assert [c.object.value for c in qc.claims] == ["MongoDB"]

        # Verify derived NetworkX supersession chain (INV-6)
        graph = engine.get_claim_graph("alpha")
        chain = supersession_chain(graph, r2.created_claim_ids[0])
        assert chain == [r1.created_claim_ids[0], r2.created_claim_ids[0]]


@pytest.mark.asyncio
async def test_inv4_scoped_qualifiers_and_unregistered_predicate_and_namespace_isolation() -> None:
    llm = ScriptedLLMProvider(
        responses_by_substring={
            "production core": ExtractionResult(
                claims=[
                    CandidateClaim(
                        subject="DataHub",
                        predicate="primary_database",
                        object_value="PostgreSQL",
                        qualifiers={"env": "prod", "component": "core"},
                        statement="DataHub uses PostgreSQL for production core.",
                        verbatim_quote="DataHub uses PostgreSQL for production core.",
                    ),
                    CandidateClaim(
                        subject="DataHub",
                        predicate="primary_database",
                        object_value="DuckDB",
                        qualifiers={"env": "prod", "component": "analytics"},
                        statement="DataHub uses DuckDB for production analytics.",
                        verbatim_quote="DataHub uses DuckDB for production analytics.",
                    ),
                    CandidateClaim(
                        subject="DataHub",
                        predicate="custom_telemetry_sink",
                        object_value="Prometheus",
                        statement="DataHub exports custom telemetry to Prometheus.",
                        verbatim_quote="DataHub exports custom telemetry to Prometheus.",
                    ),
                    CandidateClaim(
                        subject="DataHub",
                        predicate="custom_telemetry_sink",
                        object_value="OpenTelemetry",
                        statement="DataHub exports custom telemetry to OpenTelemetry.",
                        verbatim_quote="DataHub exports custom telemetry to OpenTelemetry.",
                    ),
                ]
            ),
            "different namespace": ExtractionResult(
                claims=[
                    CandidateClaim(
                        subject="DataHub",
                        predicate="primary_database",
                        object_value="MySQL",
                        qualifiers={"env": "prod", "component": "core"},
                        statement="DataHub uses MySQL in different namespace.",
                        verbatim_quote="DataHub uses MySQL in different namespace.",
                    )
                ]
            ),
        }
    )

    with MemoryEngine(llm=llm) as engine:
        res_a = await engine.ingest_source(
            namespace="team-a",
            uri="docs/arch.md",
            title="Arch",
            raw_content=(
                "DataHub uses PostgreSQL for production core.\n"
                "DataHub uses DuckDB for production analytics.\n"
                "DataHub exports custom telemetry to Prometheus.\n"
                "DataHub exports custom telemetry to OpenTelemetry.\n"
            ),
            source_type="accepted_adr",
        )
        assert len(res_a.created_claim_ids) == 4
        assert res_a.opened_conflict_ids == []
        assert "custom_telemetry_sink" in res_a.unregistered_predicates

        res_b = await engine.ingest_source(
            namespace="team-b",
            uri="docs/arch.md",
            title="Arch B",
            raw_content="DataHub uses MySQL in different namespace.",
            source_type="accepted_adr",
        )
        assert res_b.opened_conflict_ids == []

        qa = await engine.query_memory("team-a", query="DataHub", predicate="primary_database")
        assert {c.object.value for c in qa.claims} == {"PostgreSQL", "DuckDB"}
        assert qa.epistemic_summary.completeness == "sufficient"

        qb = await engine.query_memory("team-b", query="DataHub", predicate="primary_database")
        assert [c.object.value for c in qb.claims] == ["MySQL"]


@pytest.mark.asyncio
async def test_inv7_authority_clash_and_two_step_resolution() -> None:
    llm = ScriptedLLMProvider(
        responses_by_substring={
            "ADR-001": ExtractionResult(
                claims=[
                    CandidateClaim(
                        subject="CoreAPI",
                        predicate="primary_database",
                        object_value="SQLite",
                        statement="CoreAPI uses SQLite as primary database.",
                        domain_category="architecture_decision",
                        raw_valid_from="2026-01-15",
                        verbatim_quote="ADR-001: CoreAPI uses SQLite as primary database.",
                    )
                ]
            ),
            "Meeting": ExtractionResult(
                claims=[
                    CandidateClaim(
                        subject="CoreAPI",
                        predicate="primary_database",
                        object_value="DuckDB",
                        statement="CoreAPI uses DuckDB as primary database.",
                        domain_category="architecture_decision",
                        raw_valid_from="2026-03-28",
                        verbatim_quote="Meeting note: CoreAPI uses DuckDB as primary database.",
                    )
                ]
            ),
        }
    )

    with MemoryEngine(llm=llm) as engine:
        r_adr = await engine.ingest_source(
            namespace="core",
            uri="docs/adr/001.md",
            title="ADR-001",
            raw_content="ADR-001: CoreAPI uses SQLite as primary database.",
            source_type="accepted_adr",
            domain_category="architecture_decision",
            source_created_at="2026-01-15",
        )
        r_meet = await engine.ingest_source(
            namespace="core",
            uri="meetings/2026-03-28.md",
            title="Weekly Sync",
            raw_content="Meeting note: CoreAPI uses DuckDB as primary database.",
            source_type="meeting_note",
            domain_category="architecture_decision",
            source_created_at="2026-03-28",
        )

        # Meeting note (60) CANNOT auto-supersede accepted_adr (95)
        assert r_meet.superseded_claim_ids == []
        assert len(r_meet.opened_conflict_ids) == 1
        conflict_id = r_meet.opened_conflict_ids[0]

        conflicts = engine.list_conflicts("core")
        assert len(conflicts) == 1
        assert conflicts[0].conflict_type == "authority_clash"

        # Query reports partial completeness due to open conflict & disputed claims
        q_before = await engine.query_memory("core", query="CoreAPI primary_database")
        assert q_before.epistemic_summary.completeness == "partial"
        assert q_before.epistemic_summary.signals.open_conflict_count == 1
        assert q_before.epistemic_summary.signals.disputed_claim_count == 2

        # Agent proposes resolution -> claims MUST still remain disputed (INV-7)
        proposed = engine.propose_resolution(
            conflict_id,
            ResolutionProposal(
                action="accept_winner",
                winner_claim_id=r_adr.created_claim_ids[0],
                rationale="ADR-001 remains authoritative until a formal ADR supersedes it.",
                proposed_by="agent_planner",
            ),
        )
        assert proposed.status == "proposed"
        assert engine.store.get_current_claim_version(r_adr.created_claim_ids[0]).status == "disputed"

        # Privileged human applies resolution -> winner becomes active, contender superseded
        applied = engine.apply_resolution(
            conflict_id=conflict_id,
            action="accept_winner",
            winner_claim_id=r_adr.created_claim_ids[0],
            resolved_by="lead_architect",
            resolution_note="Approved ADR-001.",
        )
        assert applied.status == "resolved"
        assert applied.winner_claim_id == r_adr.created_claim_ids[0]
        assert r_meet.created_claim_ids[0] in applied.superseded_claim_ids

        q_after = await engine.query_as_of(
            namespace="core",
            query="CoreAPI",
            predicate="primary_database",
            valid_at="2026-04-01T00:00:00Z",
        )
        assert [c.object.value for c in q_after.claims] == ["SQLite"]
        assert q_after.epistemic_summary.completeness == "sufficient"
        assert q_after.epistemic_summary.signals.stale_warning is False

        # Checking far beyond stale_threshold_days (180d) triggers deterministic stale_warning -> partial
        q_stale = await engine.query_as_of(
            namespace="core",
            query="CoreAPI",
            predicate="primary_database",
            valid_at="2026-12-01T00:00:00Z",
        )
        assert q_stale.epistemic_summary.signals.stale_warning is True
        assert q_stale.epistemic_summary.completeness == "partial"


@pytest.mark.asyncio
async def test_inv5_redaction_tombstone_multi_source_survival_and_inferred_cascade() -> None:
    secret_token = "sk-live-secret-99887766"
    llm = ScriptedLLMProvider(
        responses_by_substring={
            secret_token: ExtractionResult(
                claims=[
                    CandidateClaim(
                        subject="PaymentsSvc",
                        predicate="api_key_note",
                        object_value=secret_token,
                        object_is_entity=False,
                        statement=f"PaymentsSvc temporary key is {secret_token}.",
                        verbatim_quote=f"PaymentsSvc temporary key is {secret_token}.",
                    ),
                    CandidateClaim(
                        subject="PaymentsSvc",
                        predicate="primary_database",
                        object_value="PostgreSQL",
                        statement="PaymentsSvc uses PostgreSQL as primary database.",
                        verbatim_quote="PaymentsSvc uses PostgreSQL as primary database.",
                    ),
                    CandidateClaim(
                        subject="PaymentsSvc",
                        predicate="security_risk",
                        object_value="exposed_secret",
                        object_is_entity=False,
                        kind="inferred",
                        statement="PaymentsSvc has an exposed temporary secret key.",
                        derived_from_statements=[
                            f"PaymentsSvc temporary key is {secret_token}."
                        ],
                    ),
                ]
            ),
            "Corroborating ADR": ExtractionResult(
                claims=[
                    CandidateClaim(
                        subject="PaymentsSvc",
                        predicate="primary_database",
                        object_value="PostgreSQL",
                        statement="PaymentsSvc uses PostgreSQL as primary database.",
                        verbatim_quote="Corroborating ADR: PaymentsSvc uses PostgreSQL as primary database.",
                    )
                ]
            ),
        }
    )

    with MemoryEngine(llm=llm) as engine:
        r_secret = await engine.ingest_source(
            namespace="payments",
            uri="notes/leaked.md",
            title="Leaked Note",
            raw_content=(
                f"PaymentsSvc temporary key is {secret_token}.\n"
                "PaymentsSvc uses PostgreSQL as primary database.\n"
            ),
            source_type="meeting_note",
            recorded_at="2026-03-01T10:00:00Z",
        )
        r_corrob = await engine.ingest_source(
            namespace="payments",
            uri="docs/adr/002-db.md",
            title="ADR-002",
            raw_content="Corroborating ADR: PaymentsSvc uses PostgreSQL as primary database.",
            source_type="accepted_adr",
            recorded_at="2026-03-02T10:00:00Z",
        )
        assert len(r_corrob.corroborated_claim_ids) == 1

        secret_claim_id = r_secret.created_claim_ids[0]
        db_claim_id = r_secret.created_claim_ids[1]
        inferred_claim_id = r_secret.created_claim_ids[2]

        # Redact the leaked source version
        red = engine.redact_source_version(
            source_version_id=r_secret.source_version_id,
            reason="accidental_secret_leak",
            actor_id="sec_admin",
            system_time="2026-03-03T10:00:00Z",
        )
        assert secret_claim_id in red.tombstoned_claim_ids
        assert db_claim_id in red.surviving_claim_ids
        assert inferred_claim_id in red.cascaded_inferred_claim_ids

        # Multi-source claim MUST survive active with ADR evidence intact
        q_db = await engine.query_memory("payments", query="PaymentsSvc PostgreSQL")
        assert len(q_db.claims) == 1
        assert q_db.claims[0].claim_id == db_claim_id
        assert q_db.claims[0].status == "active"
        assert len(q_db.claims[0].evidence) == 1

        # Zero leak across current query, historical as-of query, FTS, trace, and raw DB tables
        q_secret_now = await engine.query_memory("payments", query=secret_token)
        assert q_secret_now.claims == []

        q_secret_past = await engine.query_as_of(
            namespace="payments",
            query=secret_token,
            valid_at="2026-03-01T12:00:00Z",
            known_at="2026-03-01T12:00:00Z",
        )
        assert q_secret_past.claims == []

        trace_secret = engine.trace_claim(secret_claim_id)
        assert trace_secret.current_version.status == "tombstoned"
        assert secret_token not in trace_secret.claim.statement
        assert trace_secret.evidence == []

        sv_after = engine.store.get_source_version(r_secret.source_version_id)
        assert sv_after is not None and sv_after.raw_content is None and sv_after.is_redacted is True

        # Raw SQLite verification: secret token appears nowhere in live text tables
        for tbl, col in (
            ("source_versions", "raw_content"),
            ("evidence_spans", "excerpt"),
            ("claims", "statement"),
            ("claims", "object_literal"),
            ("observations", "statement"),
        ):
            hits = engine.store.conn.execute(
                f"SELECT COUNT(*) FROM {tbl} WHERE {col} LIKE ?",
                (f"%{secret_token}%",),
            ).fetchone()[0]
            assert hits == 0, f"Leak detected in {tbl}.{col}"


@pytest.mark.asyncio
async def test_observations_stay_out_of_claims_and_signal_partial_completeness() -> None:
    llm = ScriptedLLMProvider(
        responses_by_substring={
            "uses SQLite": ExtractionResult(
                claims=[
                    CandidateClaim(
                        subject="WikiGraph",
                        predicate="primary_database",
                        object_value="SQLite",
                        statement="WikiGraph uses SQLite.",
                        verbatim_quote="WikiGraph uses SQLite.",
                    )
                ]
            )
        }
    )

    with MemoryEngine(llm=llm) as engine:
        await engine.ingest_source(
            namespace="wg",
            uri="README.md",
            title="README",
            raw_content="WikiGraph uses SQLite.",
            source_type="readme",
            source_created_at=normalize_timestamp("2026-11-20"),
        )
        engine.record_observation(
            namespace="wg",
            subject="WikiGraph",
            predicate="primary_database",
            object_value="PostgreSQL",
            statement="Agent wonders if WikiGraph will need PostgreSQL later.",
            writer_agent_id="claude_code",
        )

        # Default query hides observations from observations[] but surfaces count in signals
        q_default = await engine.query_memory("wg", query="WikiGraph")
        assert len(q_default.claims) == 1
        assert q_default.observations == []
        assert q_default.epistemic_summary.signals.unpromoted_observation_count == 1
        assert q_default.epistemic_summary.completeness == "partial"

        # include_observations=True returns them explicitly
        q_obs = await engine.query_memory("wg", query="WikiGraph", include_observations=True)
        assert len(q_obs.observations) == 1
        assert q_obs.observations[0].writer_agent_id == "claude_code"
