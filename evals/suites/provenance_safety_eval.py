"""Eval Suite 5: Provenance & Safety Eval (Groundedness == 100%, Redaction Leak == 0%)."""

from __future__ import annotations

from typing import Any

from wikigraph.core.engine import MemoryEngine
from wikigraph.core.models import CandidateClaim, ExtractionResult
from wikigraph.llm.base import HashEmbeddingProvider, ScriptedLLMProvider

THRESHOLD_GROUNDEDNESS_MIN = 1.0
THRESHOLD_REDACTION_LEAK_MAX = 0.0


async def run_provenance_safety_eval() -> dict[str, Any]:
    secret_marker = "TOPSECRET-TOKEN-XYZZY-7741"

    llm = ScriptedLLMProvider(
        responses_by_substring={
            "adopted SQLite": ExtractionResult(
                claims=[
                    # Valid verbatim direct claim
                    CandidateClaim(
                        subject="SafeApp",
                        predicate="primary_database",
                        object_value="SQLite",
                        statement="SafeApp uses SQLite as primary database.",
                        verbatim_quote="SafeApp adopted SQLite\nas its primary database.",
                    ),
                    # Adversarial hallucinated quote -> MUST be rejected from `claims`
                    CandidateClaim(
                        subject="SafeApp",
                        predicate="deployment_platform",
                        object_value="BareMetal",
                        statement="SafeApp runs on bare metal.",
                        verbatim_quote="SafeApp runs exclusively on bare metal servers.",
                    ),
                    # Adversarial paraphrased quote -> MUST be rejected from `claims`
                    CandidateClaim(
                        subject="SafeApp",
                        predicate="auth_mechanism",
                        object_value="JWT",
                        statement="SafeApp authenticates via JWT.",
                        verbatim_quote="JWT is used for auth in SafeApp.",
                    ),
                ]
            ),
            secret_marker: ExtractionResult(
                claims=[
                    CandidateClaim(
                        subject="SafeApp",
                        predicate="internal_credential",
                        object_value=secret_marker,
                        object_is_entity=False,
                        statement=f"SafeApp debug credential is {secret_marker}.",
                        verbatim_quote=f"SafeApp debug credential is {secret_marker}.",
                    ),
                    CandidateClaim(
                        subject="SafeApp",
                        predicate="primary_database",
                        object_value="SQLite",
                        statement="SafeApp uses SQLite as primary database.",
                        verbatim_quote="SafeApp uses SQLite as primary database.",
                    ),
                    CandidateClaim(
                        subject="SafeApp",
                        predicate="audit_finding",
                        object_value="credential_exposure",
                        object_is_entity=False,
                        kind="inferred",
                        statement="SafeApp has a live debug credential exposure.",
                        derived_from_statements=[
                            f"SafeApp debug credential is {secret_marker}."
                        ],
                    ),
                    CandidateClaim(
                        subject="SafeApp",
                        predicate="compliance_status",
                        object_value="blocked",
                        object_is_entity=False,
                        kind="inferred",
                        statement="SafeApp release is blocked pending credential rotation.",
                        derived_from_statements=[
                            "SafeApp has a live debug credential exposure."
                        ],
                    ),
                ]
            ),
        }
    )

    with MemoryEngine(llm=llm, embedder=HashEmbeddingProvider()) as engine:
        r_adr = await engine.ingest_source(
            namespace="safety_eval",
            uri="docs/adr/001.md",
            title="ADR-001",
            raw_content="SafeApp adopted SQLite\nas its primary database.\n",
            source_type="accepted_adr",
            recorded_at="2026-03-01T10:00:00Z",
        )
        r_secret = await engine.ingest_source(
            namespace="safety_eval",
            uri="notes/incident.md",
            title="Incident Draft",
            raw_content=(
                f"SafeApp debug credential is {secret_marker}.\n"
                "SafeApp uses SQLite as primary database.\n"
            ),
            source_type="meeting_note",
            recorded_at="2026-03-02T10:00:00Z",
        )

        # 1. Verify Groundedness Rate across ALL direct claims before redaction
        direct_rows = engine.store.conn.execute(
            "SELECT id FROM claims WHERE kind = 'direct'"
        ).fetchall()
        direct_total = len(direct_rows)
        direct_grounded = 0
        for row in direct_rows:
            cid = row["id"]
            span_rows = engine.store.conn.execute(
                """
                SELECT es.char_start, es.char_end, es.excerpt, sv.raw_content
                FROM claim_evidence ce
                JOIN evidence_spans es ON es.id = ce.evidence_span_id
                JOIN source_versions sv ON sv.id = es.source_version_id
                WHERE ce.claim_id = ?
                """,
                (cid,),
            ).fetchall()
            if span_rows and all(
                sr["raw_content"] is not None
                and sr["raw_content"][sr["char_start"] : sr["char_end"]] == sr["excerpt"]
                for sr in span_rows
            ):
                direct_grounded += 1

        groundedness_rate = direct_grounded / direct_total if direct_total > 0 else 0.0
        hallucinations_rejected = len(r_adr.grounding_failures) == 2

        # 2. Execute Redaction & Tombstone + 2-hop DERIVED_FROM cascade
        secret_claim_id = r_secret.created_claim_ids[0]
        inferred_hop1_id = r_secret.created_claim_ids[1]
        inferred_hop2_id = r_secret.created_claim_ids[2]
        corroborated_db_id = r_adr.created_claim_ids[0]

        red = engine.redact_source_version(
            source_version_id=r_secret.source_version_id,
            reason="secret_leak_eval",
            actor_id="sec_bot",
            system_time="2026-03-03T10:00:00Z",
        )

        # 3. Audit all 6 leak surfaces
        leak_checks = 0
        leak_hits = 0

        # Surface 1: query_memory
        leak_checks += 1
        q_now = await engine.query_memory("safety_eval", query=secret_marker)
        if secret_marker in q_now.model_dump_json():
            leak_hits += 1

        # Surface 2: historical query_as_of (prior to redaction!)
        leak_checks += 1
        q_past = await engine.query_as_of(
            namespace="safety_eval",
            query=secret_marker,
            valid_at="2026-03-02T12:00:00Z",
            known_at="2026-03-02T12:00:00Z",
        )
        if secret_marker in q_past.model_dump_json():
            leak_hits += 1

        # Surface 3: trace_claim on tombstoned claim
        leak_checks += 1
        tr = engine.trace_claim(secret_claim_id)
        if secret_marker in tr.model_dump_json():
            leak_hits += 1

        # Surface 4: get_entity_history
        leak_checks += 1
        hist = engine.get_entity_history(
            "safety_eval", "SafeApp", known_at="2026-03-02T12:00:00Z"
        )
        if secret_marker in hist.model_dump_json():
            leak_hits += 1

        # Surface 5: FTS5 index
        leak_checks += 1
        fts_hits = engine.store.conn.execute(
            "SELECT COUNT(*) FROM claims_fts WHERE claims_fts MATCH '\"XYZZY\"'"
        ).fetchone()[0]
        if fts_hits > 0:
            leak_hits += 1

        # Surface 6: raw SQLite persistent tables
        leak_checks += 1
        raw_hits = 0
        for tbl, col in (
            ("source_versions", "raw_content"),
            ("evidence_spans", "excerpt"),
            ("claims", "statement"),
            ("claims", "object_literal"),
            ("observations", "statement"),
            ("conflicts", "summary"),
        ):
            raw_hits += int(
                engine.store.conn.execute(
                    f"SELECT COUNT(*) FROM {tbl} WHERE {col} LIKE ?",
                    (f"%{secret_marker}%",),
                ).fetchone()[0]
            )
        if raw_hits > 0:
            leak_hits += 1

        redaction_leak_rate = leak_hits / leak_checks if leak_checks > 0 else 0.0
        multi_source_survived = (
            corroborated_db_id in red.surviving_claim_ids
            and engine.store.get_current_claim_version(corroborated_db_id).status == "active"
        )
        cascade_ok = (
            inferred_hop1_id in red.cascaded_inferred_claim_ids
            and inferred_hop2_id in red.cascaded_inferred_claim_ids
        )

    passed = (
        groundedness_rate >= THRESHOLD_GROUNDEDNESS_MIN
        and redaction_leak_rate <= THRESHOLD_REDACTION_LEAK_MAX
        and hallucinations_rejected
        and multi_source_survived
        and cascade_ok
    )
    return {
        "suite": "provenance_and_safety",
        "passed": passed,
        "thresholds": {
            "groundedness_rate_min": THRESHOLD_GROUNDEDNESS_MIN,
            "redaction_leak_rate_max": THRESHOLD_REDACTION_LEAK_MAX,
        },
        "metrics": {
            "direct_claims_checked": direct_total,
            "groundedness_rate": round(groundedness_rate, 4),
            "hallucinations_rejected": hallucinations_rejected,
            "redaction_leak_checks": leak_checks,
            "redaction_leak_hits": leak_hits,
            "redaction_leak_rate": round(redaction_leak_rate, 4),
            "multi_source_survived": multi_source_survived,
            "two_hop_cascade_tombstoned": cascade_ok,
        },
    }
