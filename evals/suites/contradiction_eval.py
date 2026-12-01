"""Eval Suite 4: Contradiction Detection (4-class Confusion Matrix & False-Conflict <= 0.10)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from wikigraph.core.engine import MemoryEngine
from wikigraph.core.models import (
    CandidateClaim,
    DomainCategory,
    ExtractionResult,
    SourceType,
)
from wikigraph.llm.base import HashEmbeddingProvider, ScriptedLLMProvider

THRESHOLD_FALSE_CONFLICT_MAX = 0.10
CLASSES = ("SUPERSEDE", "CONFLICT", "COEXIST_REFINE", "CORROBORATE")


@dataclass(frozen=True)
class ContradictionScenario:
    name: str
    expected_class: str  # SUPERSEDE | CONFLICT | COEXIST_REFINE | CORROBORATE
    doc1_type: SourceType
    doc1_domain: DomainCategory
    doc1_date: str | None
    claim1: CandidateClaim
    doc2_type: SourceType
    doc2_domain: DomainCategory
    doc2_date: str | None
    claim2: CandidateClaim


def _build_scenarios() -> list[ContradictionScenario]:
    return [
        # --- SUPERSEDE (3 scenarios) ---
        ContradictionScenario(
            name="adr_db_migration",
            expected_class="SUPERSEDE",
            doc1_type="accepted_adr",
            doc1_domain="architecture_decision",
            doc1_date="2026-01-10",
            claim1=CandidateClaim(
                subject="SvcA",
                predicate="primary_database",
                object_value="MongoDB",
                statement="SvcA uses MongoDB.",
                raw_valid_from="2026-01-10",
                verbatim_quote="SvcA uses MongoDB.",
            ),
            doc2_type="accepted_adr",
            doc2_domain="architecture_decision",
            doc2_date="2026-03-15",
            claim2=CandidateClaim(
                subject="SvcA",
                predicate="primary_database",
                object_value="PostgreSQL",
                statement="SvcA uses PostgreSQL.",
                raw_valid_from="2026-03-15",
                verbatim_quote="SvcA uses PostgreSQL.",
            ),
        ),
        ContradictionScenario(
            name="runtime_code_doc_outranks_adr",
            expected_class="SUPERSEDE",
            doc1_type="accepted_adr",
            doc1_domain="runtime_behavior",
            doc1_date="2026-01-20",
            claim1=CandidateClaim(
                subject="SvcB",
                predicate="api_protocol",
                object_value="REST",
                object_is_entity=False,
                domain_category="runtime_behavior",
                statement="SvcB exposes REST API.",
                raw_valid_from="2026-01-20",
                verbatim_quote="SvcB exposes REST API.",
            ),
            doc2_type="code_doc",
            doc2_domain="runtime_behavior",
            doc2_date="2026-02-20",
            claim2=CandidateClaim(
                subject="SvcB",
                predicate="api_protocol",
                object_value="gRPC",
                object_is_entity=False,
                domain_category="runtime_behavior",
                statement="SvcB exposes gRPC API.",
                raw_valid_from="2026-02-20",
                verbatim_quote="SvcB exposes gRPC API.",
            ),
        ),
        ContradictionScenario(
            name="schedule_meeting_outranks_adr",
            expected_class="SUPERSEDE",
            doc1_type="accepted_adr",
            doc1_domain="project_schedule",
            doc1_date="2026-01-05",
            claim1=CandidateClaim(
                subject="SvcC",
                predicate="target_release_date",
                object_value="2026-04-01",
                object_is_entity=False,
                domain_category="project_schedule",
                statement="SvcC targets 2026-04-01 release.",
                raw_valid_from="2026-01-05",
                verbatim_quote="SvcC targets 2026-04-01 release.",
            ),
            doc2_type="meeting_note",
            doc2_domain="project_schedule",
            doc2_date="2026-02-10",
            claim2=CandidateClaim(
                subject="SvcC",
                predicate="target_release_date",
                object_value="2026-05-15",
                object_is_entity=False,
                domain_category="project_schedule",
                statement="SvcC targets 2026-05-15 release.",
                raw_valid_from="2026-02-10",
                verbatim_quote="SvcC targets 2026-05-15 release.",
            ),
        ),
        # --- CONFLICT (4 scenarios) ---
        ContradictionScenario(
            name="meeting_cannot_supersede_adr",
            expected_class="CONFLICT",
            doc1_type="accepted_adr",
            doc1_domain="architecture_decision",
            doc1_date="2026-01-10",
            claim1=CandidateClaim(
                subject="SvcD",
                predicate="primary_database",
                object_value="SQLite",
                statement="SvcD uses SQLite.",
                raw_valid_from="2026-01-10",
                verbatim_quote="SvcD uses SQLite.",
            ),
            doc2_type="meeting_note",
            doc2_domain="architecture_decision",
            doc2_date="2026-03-28",
            claim2=CandidateClaim(
                subject="SvcD",
                predicate="primary_database",
                object_value="DuckDB",
                statement="SvcD uses DuckDB.",
                raw_valid_from="2026-03-28",
                verbatim_quote="SvcD uses DuckDB.",
            ),
        ),
        ContradictionScenario(
            name="agent_note_cannot_supersede_adr",
            expected_class="CONFLICT",
            doc1_type="accepted_adr",
            doc1_domain="architecture_decision",
            doc1_date="2026-01-10",
            claim1=CandidateClaim(
                subject="SvcE",
                predicate="auth_mechanism",
                object_value="OAuth2",
                statement="SvcE uses OAuth2.",
                raw_valid_from="2026-01-10",
                verbatim_quote="SvcE uses OAuth2.",
            ),
            doc2_type="agent_note",
            doc2_domain="architecture_decision",
            doc2_date="2026-04-01",
            claim2=CandidateClaim(
                subject="SvcE",
                predicate="auth_mechanism",
                object_value="BasicAuth",
                statement="SvcE uses BasicAuth.",
                raw_valid_from="2026-04-01",
                verbatim_quote="SvcE uses BasicAuth.",
            ),
        ),
        ContradictionScenario(
            name="fuzzy_temporal_overlap_conflict",
            expected_class="CONFLICT",
            doc1_type="accepted_adr",
            doc1_domain="architecture_decision",
            doc1_date="2026-01-15",
            claim1=CandidateClaim(
                subject="SvcF",
                predicate="primary_database",
                object_value="PostgreSQL",
                statement="SvcF adopted PostgreSQL in 2026 Q1.",
                raw_valid_from="2026 Q1",
                verbatim_quote="SvcF adopted PostgreSQL in 2026 Q1.",
            ),
            doc2_type="accepted_adr",
            doc2_domain="architecture_decision",
            doc2_date="2026-02-15",
            claim2=CandidateClaim(
                subject="SvcF",
                predicate="primary_database",
                object_value="MySQL",
                statement="SvcF adopted MySQL on 2026-02-15.",
                raw_valid_from="2026-02-15",
                verbatim_quote="SvcF adopted MySQL on 2026-02-15.",
            ),
        ),
        ContradictionScenario(
            name="undated_equal_authority_clash",
            expected_class="CONFLICT",
            doc1_type="readme",
            doc1_domain="architecture_decision",
            doc1_date=None,
            claim1=CandidateClaim(
                subject="SvcG",
                predicate="architecture_style",
                object_value="monolith",
                object_is_entity=False,
                statement="SvcG is a modular monolith.",
                verbatim_quote="SvcG is a modular monolith.",
            ),
            doc2_type="readme",
            doc2_domain="architecture_decision",
            doc2_date=None,
            claim2=CandidateClaim(
                subject="SvcG",
                predicate="architecture_style",
                object_value="microservices",
                object_is_entity=False,
                statement="SvcG uses microservices.",
                verbatim_quote="SvcG uses microservices.",
            ),
        ),
        # --- COEXIST_REFINE (3 scenarios) ---
        ContradictionScenario(
            name="scoped_prod_vs_analytics_coexist",
            expected_class="COEXIST_REFINE",
            doc1_type="accepted_adr",
            doc1_domain="architecture_decision",
            doc1_date="2026-01-10",
            claim1=CandidateClaim(
                subject="SvcH",
                predicate="primary_database",
                object_value="PostgreSQL",
                qualifiers={"env": "prod", "component": "core"},
                statement="SvcH uses PostgreSQL for prod core.",
                verbatim_quote="SvcH uses PostgreSQL for prod core.",
            ),
            doc2_type="accepted_adr",
            doc2_domain="architecture_decision",
            doc2_date="2026-02-10",
            claim2=CandidateClaim(
                subject="SvcH",
                predicate="primary_database",
                object_value="DuckDB",
                qualifiers={"env": "prod", "component": "analytics"},
                statement="SvcH uses DuckDB for prod analytics.",
                verbatim_quote="SvcH uses DuckDB for prod analytics.",
            ),
        ),
        ContradictionScenario(
            name="qualifier_refinement",
            expected_class="COEXIST_REFINE",
            doc1_type="accepted_adr",
            doc1_domain="architecture_decision",
            doc1_date="2026-01-10",
            claim1=CandidateClaim(
                subject="SvcI",
                predicate="primary_database",
                object_value="PostgreSQL",
                qualifiers={},
                statement="SvcI uses PostgreSQL.",
                verbatim_quote="SvcI uses PostgreSQL.",
            ),
            doc2_type="code_doc",
            doc2_domain="architecture_decision",
            doc2_date="2026-02-10",
            claim2=CandidateClaim(
                subject="SvcI",
                predicate="primary_database",
                object_value="DuckDB",
                qualifiers={"component": "analytics"},
                statement="SvcI uses DuckDB for analytics.",
                verbatim_quote="SvcI uses DuckDB for analytics.",
            ),
        ),
        ContradictionScenario(
            name="multi_valued_libraries_coexist",
            expected_class="COEXIST_REFINE",
            doc1_type="readme",
            doc1_domain="runtime_behavior",
            doc1_date="2026-01-10",
            claim1=CandidateClaim(
                subject="SvcJ",
                predicate="uses_library",
                object_value="FastAPI",
                statement="SvcJ uses FastAPI.",
                verbatim_quote="SvcJ uses FastAPI.",
            ),
            doc2_type="readme",
            doc2_domain="runtime_behavior",
            doc2_date="2026-01-15",
            claim2=CandidateClaim(
                subject="SvcJ",
                predicate="uses_library",
                object_value="Pydantic",
                statement="SvcJ uses Pydantic.",
                verbatim_quote="SvcJ uses Pydantic.",
            ),
        ),
        # --- CORROBORATE (2 scenarios) ---
        ContradictionScenario(
            name="readme_corroborates_adr",
            expected_class="CORROBORATE",
            doc1_type="accepted_adr",
            doc1_domain="architecture_decision",
            doc1_date="2026-01-10",
            claim1=CandidateClaim(
                subject="SvcK",
                predicate="primary_database",
                object_value="SQLite",
                statement="SvcK uses SQLite.",
                verbatim_quote="SvcK uses SQLite.",
            ),
            doc2_type="readme",
            doc2_domain="architecture_decision",
            doc2_date="2026-02-01",
            claim2=CandidateClaim(
                subject="SvcK",
                predicate="primary_database",
                object_value="SQLite",
                statement="SvcK uses SQLite.",
                verbatim_quote="README confirms SvcK uses SQLite.",
            ),
        ),
        ContradictionScenario(
            name="code_doc_corroborates_adr",
            expected_class="CORROBORATE",
            doc1_type="accepted_adr",
            doc1_domain="runtime_behavior",
            doc1_date="2026-01-10",
            claim1=CandidateClaim(
                subject="SvcL",
                predicate="api_protocol",
                object_value="MCP",
                object_is_entity=False,
                statement="SvcL exposes MCP.",
                verbatim_quote="SvcL exposes MCP.",
            ),
            doc2_type="code_doc",
            doc2_domain="runtime_behavior",
            doc2_date="2026-02-15",
            claim2=CandidateClaim(
                subject="SvcL",
                predicate="api_protocol",
                object_value="MCP",
                object_is_entity=False,
                statement="SvcL exposes MCP.",
                verbatim_quote="Code confirms SvcL exposes MCP.",
            ),
        ),
    ]


async def run_contradiction_eval() -> dict[str, Any]:
    scenarios = _build_scenarios()
    confusion: dict[str, dict[str, int]] = {
        gold: {pred: 0 for pred in CLASSES} for gold in CLASSES
    }
    non_conflict_total = 0
    false_conflicts = 0
    correct = 0

    for sc in scenarios:
        llm = ScriptedLLMProvider(
            responses_by_substring={
                sc.claim1.verbatim_quote: ExtractionResult(claims=[sc.claim1]),
                sc.claim2.verbatim_quote: ExtractionResult(claims=[sc.claim2]),
            }
        )
        with MemoryEngine(llm=llm, embedder=HashEmbeddingProvider()) as engine:
            await engine.ingest_source(
                namespace=f"eval_c_{sc.name}",
                uri="doc1.md",
                title="Doc 1",
                raw_content=sc.claim1.verbatim_quote,
                source_type=sc.doc1_type,
                domain_category=sc.doc1_domain,
                source_created_at=sc.doc1_date,
                recorded_at="2026-01-15T10:00:00Z",
            )
            res2 = await engine.ingest_source(
                namespace=f"eval_c_{sc.name}",
                uri="doc2.md",
                title="Doc 2",
                raw_content=sc.claim2.verbatim_quote,
                source_type=sc.doc2_type,
                domain_category=sc.doc2_domain,
                source_created_at=sc.doc2_date,
                recorded_at="2026-03-30T10:00:00Z",
            )

        if res2.opened_conflict_ids:
            predicted = "CONFLICT"
        elif res2.superseded_claim_ids:
            predicted = "SUPERSEDE"
        elif res2.corroborated_claim_ids:
            predicted = "CORROBORATE"
        else:
            predicted = "COEXIST_REFINE"

        confusion[sc.expected_class][predicted] += 1
        if predicted == sc.expected_class:
            correct += 1
        if sc.expected_class != "CONFLICT":
            non_conflict_total += 1
            if predicted == "CONFLICT":
                false_conflicts += 1

    accuracy = correct / len(scenarios) if scenarios else 0.0
    false_conflict_rate = false_conflicts / non_conflict_total if non_conflict_total > 0 else 0.0
    passed = false_conflict_rate <= THRESHOLD_FALSE_CONFLICT_MAX and accuracy >= 0.90

    return {
        "suite": "contradiction_detection",
        "passed": passed,
        "thresholds": {
            "false_conflict_rate_max": THRESHOLD_FALSE_CONFLICT_MAX,
            "accuracy_min": 0.90,
        },
        "metrics": {
            "scenarios_total": len(scenarios),
            "correct": correct,
            "accuracy": round(accuracy, 4),
            "false_conflicts": false_conflicts,
            "false_conflict_rate": round(false_conflict_rate, 4),
            "confusion_matrix": confusion,
        },
    }
