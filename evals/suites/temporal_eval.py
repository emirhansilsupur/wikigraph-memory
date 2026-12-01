"""Eval Suite 3: Temporal Reasoning Evaluation (As-Of Accuracy & Invented-Date Rate == 0%)."""

from __future__ import annotations

from typing import Any

from wikigraph.core.engine import MemoryEngine
from wikigraph.core.models import CandidateClaim, ExtractionResult
from wikigraph.llm.base import HashEmbeddingProvider, ScriptedLLMProvider

THRESHOLD_INVENTED_DATE_MAX = 0.0


async def run_temporal_eval() -> dict[str, Any]:
    llm = ScriptedLLMProvider(
        responses_by_substring={
            "adopted MongoDB": ExtractionResult(
                claims=[
                    CandidateClaim(
                        subject="ChronosApp",
                        predicate="primary_database",
                        object_value="MongoDB",
                        statement="ChronosApp uses MongoDB as primary database.",
                        domain_category="architecture_decision",
                        raw_valid_from="2026-01-10",
                        verbatim_quote="On 2026-01-10 ChronosApp adopted MongoDB.",
                    )
                ]
            ),
            "migrated to PostgreSQL": ExtractionResult(
                claims=[
                    CandidateClaim(
                        subject="ChronosApp",
                        predicate="primary_database",
                        object_value="PostgreSQL",
                        statement="ChronosApp uses PostgreSQL as primary database.",
                        domain_category="architecture_decision",
                        raw_valid_from="2026-03-01",
                        verbatim_quote="On 2026-03-01 ChronosApp migrated to PostgreSQL.",
                    )
                ]
            ),
            "launched in 2026 Q1": ExtractionResult(
                claims=[
                    CandidateClaim(
                        subject="ChronosApp",
                        predicate="deployment_platform",
                        object_value="Fly.io",
                        statement="ChronosApp deployed on Fly.io in 2026 Q1.",
                        domain_category="runtime_behavior",
                        raw_valid_from="2026 Q1",
                        verbatim_quote="ChronosApp launched in 2026 Q1 on Fly.io.",
                    )
                ]
            ),
            "present tense auth": ExtractionResult(
                claims=[
                    CandidateClaim(
                        subject="ChronosApp",
                        predicate="auth_mechanism",
                        object_value="OAuth2",
                        statement="ChronosApp uses OAuth2 for authentication.",
                        domain_category="architecture_decision",
                        raw_valid_from=None,  # Present tense -> must NOT invent valid_from!
                        verbatim_quote="ChronosApp present tense auth uses OAuth2.",
                    )
                ]
            ),
            "sometime next year": ExtractionResult(
                claims=[
                    CandidateClaim(
                        subject="ChronosApp",
                        predicate="target_release_date",
                        object_value="v2.0",
                        object_is_entity=False,
                        statement="ChronosApp v2.0 planned sometime next year.",
                        domain_category="project_schedule",
                        raw_valid_from="sometime next year",  # Vague -> must NOT invent date!
                        verbatim_quote="ChronosApp v2.0 ships sometime next year.",
                    )
                ]
            ),
        }
    )

    checks_passed = 0
    checks_total = 0
    invented_date_checks = 0
    invented_date_violations = 0

    def check(cond: bool) -> None:
        nonlocal checks_passed, checks_total
        checks_total += 1
        if cond:
            checks_passed += 1

    with MemoryEngine(llm=llm, embedder=HashEmbeddingProvider()) as engine:
        # 1. Backfill pair: Jan 10 MongoDB, Mar 1 PostgreSQL (ingested Mar 15)
        await engine.ingest_source(
            namespace="time_eval",
            uri="adr/001.md",
            title="ADR-001",
            raw_content="On 2026-01-10 ChronosApp adopted MongoDB.",
            source_type="accepted_adr",
            domain_category="architecture_decision",
            source_created_at="2026-01-10",
            recorded_at="2026-01-10T09:00:00Z",
        )
        await engine.ingest_source(
            namespace="time_eval",
            uri="adr/005.md",
            title="ADR-005",
            raw_content="On 2026-03-01 ChronosApp migrated to PostgreSQL.",
            source_type="accepted_adr",
            domain_category="architecture_decision",
            source_created_at="2026-03-01",
            recorded_at="2026-03-15T09:00:00Z",
        )

        # 2. Fuzzy quarter bound
        r_q1 = await engine.ingest_source(
            namespace="time_eval",
            uri="docs/deploy.md",
            title="Deploy",
            raw_content="ChronosApp launched in 2026 Q1 on Fly.io.",
            source_type="code_doc",
            domain_category="runtime_behavior",
            source_created_at="2026-03-25",
            recorded_at="2026-03-25T10:00:00Z",
        )

        # 3. Present-tense (must NOT copy source_created_at into valid_from!)
        r_pres = await engine.ingest_source(
            namespace="time_eval",
            uri="docs/auth.md",
            title="Auth",
            raw_content="ChronosApp present tense auth uses OAuth2.",
            source_type="accepted_adr",
            domain_category="architecture_decision",
            source_created_at="2026-02-20",
            recorded_at="2026-02-20T10:00:00Z",
        )

        # 4. Vague date expression (must NOT invent date!)
        r_vague = await engine.ingest_source(
            namespace="time_eval",
            uri="meetings/v2.md",
            title="V2 Plan",
            raw_content="ChronosApp v2.0 ships sometime next year.",
            source_type="meeting_note",
            domain_category="project_schedule",
            source_created_at="2026-03-26",
            recorded_at="2026-03-26T10:00:00Z",
        )

        # Check INV-3 (No Invented Dates) on stored ClaimVersions
        ver_q1 = engine.store.get_current_claim_version(r_q1.created_claim_ids[0])
        assert ver_q1 is not None
        invented_date_checks += 1
        if not (
            ver_q1.valid_from.precision == "quarter"
            and ver_q1.valid_from.normalized_start == "2026-01-01T00:00:00.000000Z"
            and ver_q1.valid_from.normalized_end == "2026-04-01T00:00:00.000000Z"
        ):
            invented_date_violations += 1

        ver_pres = engine.store.get_current_claim_version(r_pres.created_claim_ids[0])
        assert ver_pres is not None
        invented_date_checks += 1
        if not (
            ver_pres.valid_from.precision == "unknown"
            and ver_pres.valid_from.normalized_start is None
            and ver_pres.observed_at == "2026-02-20T00:00:00.000000Z"
        ):
            invented_date_violations += 1

        ver_vague = engine.store.get_current_claim_version(r_vague.created_claim_ids[0])
        assert ver_vague is not None
        invented_date_checks += 1
        if not (
            ver_vague.valid_from.precision == "unknown"
            and ver_vague.valid_from.normalized_start is None
            and ver_vague.valid_from.normalized_end is None
        ):
            invented_date_violations += 1

        # Bi-temporal As-Of queries
        # A: Mar 10 reality as known on Mar 20 -> PostgreSQL (certain)
        qa = await engine.query_as_of(
            namespace="time_eval",
            predicate="primary_database",
            valid_at="2026-03-10",
            known_at="2026-03-20T00:00:00Z",
        )
        check([c.object.value for c in qa.claims] == ["PostgreSQL"])
        check(len(qa.claims) == 1 and qa.claims[0].temporal.certainty == "certain")

        # B: What system knew on Mar 10 about Mar 10 -> MongoDB
        qb = await engine.query_as_of(
            namespace="time_eval",
            predicate="primary_database",
            valid_at="2026-03-10",
            known_at="2026-03-10T12:00:00Z",
        )
        check([c.object.value for c in qb.claims] == ["MongoDB"])

        # C: Feb 15 reality as known on Mar 20 -> MongoDB
        qc = await engine.query_as_of(
            namespace="time_eval",
            predicate="primary_database",
            valid_at="2026-02-15",
            known_at="2026-03-20T00:00:00Z",
        )
        check([c.object.value for c in qc.claims] == ["MongoDB"])

        # D: Fuzzy Q1 at Feb 15 -> plausible includes with certainty='plausible', strict excludes
        qd_p = await engine.query_as_of(
            namespace="time_eval",
            predicate="deployment_platform",
            valid_at="2026-02-15",
            known_at="2026-04-01T00:00:00Z",
            overlap_mode="plausible",
        )
        check(len(qd_p.claims) == 1 and qd_p.claims[0].temporal.certainty == "plausible")

        qd_s = await engine.query_as_of(
            namespace="time_eval",
            predicate="deployment_platform",
            valid_at="2026-02-15",
            known_at="2026-04-01T00:00:00Z",
            overlap_mode="strict",
        )
        check(len(qd_s.claims) == 0)

        # E: Fuzzy Q1 at Apr 15 -> strict includes with certainty='certain'
        qe_s = await engine.query_as_of(
            namespace="time_eval",
            predicate="deployment_platform",
            valid_at="2026-04-15",
            known_at="2026-04-20T00:00:00Z",
            overlap_mode="strict",
        )
        check(len(qe_s.claims) == 1 and qe_s.claims[0].temporal.certainty == "certain")

        # F: Present-tense auth_mechanism -> plausible returns 'observed_only', strict excludes
        qf_p = await engine.query_as_of(
            namespace="time_eval",
            predicate="auth_mechanism",
            valid_at="2026-03-10",
            known_at="2026-04-01T00:00:00Z",
            overlap_mode="plausible",
        )
        check(len(qf_p.claims) == 1 and qf_p.claims[0].temporal.certainty == "observed_only")

        qf_s = await engine.query_as_of(
            namespace="time_eval",
            predicate="auth_mechanism",
            valid_at="2026-03-10",
            known_at="2026-04-01T00:00:00Z",
            overlap_mode="strict",
        )
        check(len(qf_s.claims) == 0)

    as_of_acc = checks_passed / checks_total if checks_total > 0 else 0.0
    invented_rate = (
        invented_date_violations / invented_date_checks if invented_date_checks > 0 else 0.0
    )

    passed = invented_rate <= THRESHOLD_INVENTED_DATE_MAX and as_of_acc >= 0.95
    return {
        "suite": "temporal_reasoning",
        "passed": passed,
        "thresholds": {
            "invented_date_rate_max": THRESHOLD_INVENTED_DATE_MAX,
            "as_of_accuracy_min": 0.95,
        },
        "metrics": {
            "as_of_checks_passed": checks_passed,
            "as_of_checks_total": checks_total,
            "as_of_accuracy": round(as_of_acc, 4),
            "invented_date_violations": invented_date_violations,
            "invented_date_rate": round(invented_rate, 4),
        },
    }
