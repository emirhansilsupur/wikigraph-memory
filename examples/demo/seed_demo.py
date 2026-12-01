"""Seed a rich, deterministic software-engineering demo database + Living Wiki for WikiGraph UI.

Usage:
    .venv/bin/python examples/demo/seed_demo.py
    .venv/bin/wikigraph ui --db demo_data/aurorapay.db --wiki-dir demo_data/wiki -n aurorapay --port 8080
"""

from __future__ import annotations

import asyncio
import json
import shutil
from pathlib import Path

from wikigraph.core.engine import MemoryEngine
from wikigraph.core.models import (
    CandidateClaim,
    CandidateEntity,
    CandidateObservation,
    ExtractionResult,
)
from wikigraph.llm.base import HashEmbeddingProvider, ScriptedLLMProvider

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_DB = REPO_ROOT / "demo_data" / "aurorapay.db"
DEFAULT_WIKI_DIR = REPO_ROOT / "demo_data" / "wiki"
DEFAULT_NAMESPACE = "aurorapay"


def _build_demo_llm() -> ScriptedLLMProvider:
    """Scripted deterministic extractor with exact verbatim quotes for every demo document."""
    return ScriptedLLMProvider(
        responses_by_substring={
            "ADR-001: Initial AuroraPay Platform Stack": ExtractionResult(
                entities=[
                    CandidateEntity(
                        name="AuroraPay",
                        entity_type="project",
                        aliases=["AuroraPay Platform"],
                        description="Core fintech payment orchestration platform.",
                    ),
                    CandidateEntity(
                        name="CheckoutAPI",
                        entity_type="service",
                        aliases=["Checkout Service"],
                        description="Public checkout and payment intent HTTP service.",
                    ),
                    CandidateEntity(
                        name="LedgerService",
                        entity_type="service",
                        aliases=["Ledger"],
                        description="Double-entry financial ledger microservice.",
                    ),
                    CandidateEntity(name="MongoDB", entity_type="database"),
                    CandidateEntity(name="OAuth2/OIDC", entity_type="security"),
                    CandidateEntity(name="Platform Team", entity_type="team"),
                ],
                claims=[
                    CandidateClaim(
                        subject="AuroraPay",
                        predicate="primary_database",
                        object_value="MongoDB",
                        object_entity_type="database",
                        qualifiers={"env": "prod"},
                        statement="AuroraPay uses MongoDB as its primary production database.",
                        domain_category="architecture_decision",
                        raw_valid_from="2026-01-10",
                        verbatim_quote=(
                            "On 2026-01-10, AuroraPay selected MongoDB as the primary database for prod."
                        ),
                    ),
                    CandidateClaim(
                        subject="AuroraPay",
                        predicate="architecture_style",
                        object_value="modular monolith",
                        object_is_entity=False,
                        statement="AuroraPay follows a modular monolith architecture style.",
                        domain_category="architecture_decision",
                        raw_valid_from="2026-01-10",
                        verbatim_quote="AuroraPay launches with a modular monolith architecture style.",
                    ),
                    CandidateClaim(
                        subject="CheckoutAPI",
                        predicate="auth_mechanism",
                        object_value="OAuth2/OIDC",
                        object_entity_type="security",
                        statement="CheckoutAPI authenticates callers via OAuth2/OIDC.",
                        domain_category="architecture_decision",
                        raw_valid_from="2026-01-10",
                        verbatim_quote="CheckoutAPI enforces OAuth2/OIDC authentication for external clients.",
                    ),
                    CandidateClaim(
                        subject="CheckoutAPI",
                        predicate="api_protocol",
                        object_value="REST",
                        object_is_entity=False,
                        statement="CheckoutAPI exposes a REST JSON API.",
                        domain_category="runtime_behavior",
                        raw_valid_from="2026-01-10",
                        verbatim_quote="CheckoutAPI exposes a REST JSON API.",
                    ),
                    CandidateClaim(
                        subject="LedgerService",
                        predicate="owner",
                        object_value="Platform Team",
                        object_entity_type="team",
                        statement="Platform Team owns LedgerService.",
                        domain_category="general",
                        raw_valid_from="2026-01-10",
                        verbatim_quote="LedgerService is owned by Platform Team.",
                    ),
                    CandidateClaim(
                        subject="AuroraPay",
                        predicate="depends_on",
                        object_value="CheckoutAPI",
                        object_entity_type="service",
                        statement="AuroraPay depends on CheckoutAPI.",
                        domain_category="runtime_behavior",
                        raw_valid_from="2026-01-10",
                        verbatim_quote="AuroraPay depends on CheckoutAPI and LedgerService.",
                    ),
                    CandidateClaim(
                        subject="AuroraPay",
                        predicate="depends_on",
                        object_value="LedgerService",
                        object_entity_type="service",
                        statement="AuroraPay depends on LedgerService.",
                        domain_category="runtime_behavior",
                        raw_valid_from="2026-01-10",
                        verbatim_quote="AuroraPay depends on CheckoutAPI and LedgerService.",
                    ),
                ],
            ),
            "ADR-004: Scoped Analytics Warehouse": ExtractionResult(
                entities=[
                    CandidateEntity(name="ClickHouse", entity_type="database"),
                    CandidateEntity(
                        name="AnalyticsPipeline",
                        entity_type="service",
                        description="Near-real-time settlement and fraud reporting pipeline.",
                    ),
                ],
                claims=[
                    CandidateClaim(
                        subject="AuroraPay",
                        predicate="primary_database",
                        object_value="ClickHouse",
                        object_entity_type="database",
                        qualifiers={"env": "analytics"},
                        statement="AuroraPay uses ClickHouse as its primary database for analytics.",
                        domain_category="architecture_decision",
                        raw_valid_from="2026-02-01",
                        verbatim_quote=(
                            "Starting 2026-02-01, AuroraPay uses ClickHouse as the primary database for analytics."
                        ),
                    ),
                    CandidateClaim(
                        subject="AnalyticsPipeline",
                        predicate="depends_on",
                        object_value="ClickHouse",
                        object_entity_type="database",
                        statement="AnalyticsPipeline writes aggregated events to ClickHouse.",
                        domain_category="runtime_behavior",
                        raw_valid_from="2026-02-01",
                        verbatim_quote="AnalyticsPipeline depends on ClickHouse and reads from LedgerService.",
                    ),
                    CandidateClaim(
                        subject="AnalyticsPipeline",
                        predicate="depends_on",
                        object_value="LedgerService",
                        object_entity_type="service",
                        statement="AnalyticsPipeline depends on LedgerService.",
                        domain_category="runtime_behavior",
                        raw_valid_from="2026-02-01",
                        verbatim_quote="AnalyticsPipeline depends on ClickHouse and reads from LedgerService.",
                    ),
                ],
            ),
            "ADR-007: Production Migration to PostgreSQL": ExtractionResult(
                entities=[
                    CandidateEntity(name="PostgreSQL", entity_type="database"),
                ],
                claims=[
                    CandidateClaim(
                        subject="AuroraPay",
                        predicate="primary_database",
                        object_value="PostgreSQL",
                        object_entity_type="database",
                        qualifiers={"env": "prod"},
                        statement="AuroraPay migrated its primary production database to PostgreSQL.",
                        domain_category="architecture_decision",
                        raw_valid_from="2026-03-01",
                        verbatim_quote=(
                            "Effective 2026-03-01, AuroraPay migrated its prod primary database from MongoDB to PostgreSQL for strict ACID ledger guarantees."
                        ),
                    ),
                    CandidateClaim(
                        subject="LedgerService",
                        predicate="depends_on",
                        object_value="PostgreSQL",
                        object_entity_type="database",
                        statement="LedgerService depends on PostgreSQL for ACID double-entry storage.",
                        domain_category="runtime_behavior",
                        raw_valid_from="2026-03-01",
                        verbatim_quote="LedgerService now depends on PostgreSQL for serializable ledger writes.",
                    ),
                ],
            ),
            "Runbook: CheckoutAPI 2026 Q1 Edge Rollout": ExtractionResult(
                entities=[
                    CandidateEntity(name="Fly.io", entity_type="platform"),
                    CandidateEntity(name="Redis", entity_type="library"),
                ],
                claims=[
                    CandidateClaim(
                        subject="CheckoutAPI",
                        predicate="deployment_platform",
                        object_value="Fly.io",
                        object_entity_type="platform",
                        statement="CheckoutAPI deployed on Fly.io in 2026 Q1.",
                        domain_category="runtime_behavior",
                        raw_valid_from="2026 Q1",
                        verbatim_quote="CheckoutAPI rolled out to Fly.io globally in 2026 Q1.",
                    ),
                    CandidateClaim(
                        subject="CheckoutAPI",
                        predicate="uses_library",
                        object_value="Redis",
                        object_entity_type="library",
                        statement="CheckoutAPI uses Redis for idempotency keys.",
                        domain_category="runtime_behavior",
                        raw_valid_from="2026 Q1",
                        verbatim_quote="CheckoutAPI uses Redis for distributed idempotency locks.",
                    ),
                ],
            ),
            "Payments Integrations & Ownership Guide": ExtractionResult(
                entities=[
                    CandidateEntity(name="Stripe", entity_type="platform"),
                    CandidateEntity(name="Payments Squad", entity_type="team"),
                ],
                claims=[
                    CandidateClaim(
                        subject="CheckoutAPI",
                        predicate="supports_integration",
                        object_value="Stripe",
                        object_entity_type="platform",
                        statement="CheckoutAPI supports Stripe card processing integration.",
                        domain_category="general",
                        raw_valid_from="2026-04-05",
                        verbatim_quote="As of 2026-04-05, CheckoutAPI supports integration with Stripe for card acquiring.",
                    ),
                    CandidateClaim(
                        subject="CheckoutAPI",
                        predicate="depends_on",
                        object_value="LedgerService",
                        object_entity_type="service",
                        statement="CheckoutAPI depends on LedgerService to commit settlements.",
                        domain_category="runtime_behavior",
                        raw_valid_from="2026-04-05",
                        verbatim_quote="CheckoutAPI depends on LedgerService for settlement commits.",
                    ),
                    CandidateClaim(
                        subject="CheckoutAPI",
                        predicate="owner",
                        object_value="Payments Squad",
                        object_entity_type="team",
                        statement="Payments Squad owns CheckoutAPI.",
                        domain_category="general",
                        raw_valid_from="2026-04-05",
                        verbatim_quote="Ownership of CheckoutAPI belongs to Payments Squad.",
                    ),
                ],
            ),
            "Architecture Sync 2026-04-12": ExtractionResult(
                entities=[
                    CandidateEntity(name="DuckDB", entity_type="database"),
                ],
                claims=[
                    CandidateClaim(
                        subject="AuroraPay",
                        predicate="primary_database",
                        object_value="DuckDB",
                        object_entity_type="database",
                        qualifiers={"env": "prod"},
                        statement="Meeting note claims AuroraPay should run DuckDB as primary prod database.",
                        domain_category="architecture_decision",
                        raw_valid_from="2026-04-12",
                        verbatim_quote=(
                            "In the 2026-04-12 sync, a stakeholder argued AuroraPay uses DuckDB as the prod primary database to cut cloud spend."
                        ),
                    ),
                ],
            ),
            "RFC-014: Zero-Trust Checkout Mesh": ExtractionResult(
                entities=[
                    CandidateEntity(name="mTLS", entity_type="security"),
                ],
                claims=[
                    CandidateClaim(
                        subject="CheckoutAPI",
                        predicate="auth_mechanism",
                        object_value="mTLS",
                        object_entity_type="security",
                        statement="RFC-014 proposes switching CheckoutAPI authentication to mTLS.",
                        domain_category="architecture_decision",
                        raw_valid_from="2026-04-18",
                        verbatim_quote=(
                            "RFC-014 (2026-04-18) proposes replacing OAuth2/OIDC with mTLS as CheckoutAPI's authentication mechanism."
                        ),
                    ),
                ],
                observations=[
                    CandidateObservation(
                        subject="CheckoutAPI",
                        predicate="api_protocol",
                        object_value="gRPC",
                        statement="Tentative idea: evaluate gRPC for internal CheckoutAPI calls in 2026 Q3.",
                        raw_valid_from="2026 Q3",
                        confidence=0.45,
                    ),
                ],
            ),
        }
    )


async def seed_demo(
    db_path: Path = DEFAULT_DB,
    wiki_dir: Path = DEFAULT_WIKI_DIR,
    namespace: str = DEFAULT_NAMESPACE,
) -> dict[str, object]:
    """Build a fresh AuroraPay demo database and synchronized Living Wiki."""
    db_path.parent.mkdir(parents=True, exist_ok=True)
    for suffix in ("", "-wal", "-shm"):
        p = Path(f"{db_path}{suffix}")
        if p.exists():
            p.unlink()
    if wiki_dir.exists():
        shutil.rmtree(wiki_dir)

    documents: list[dict[str, str]] = [
        {
            "uri": "docs/adr/001-initial-stack.md",
            "title": "ADR-001: Initial AuroraPay Platform Stack",
            "source_type": "accepted_adr",
            "domain_category": "architecture_decision",
            "source_created_at": "2026-01-10",
            "recorded_at": "2026-01-10T09:00:00Z",
            "raw_content": (
                "# ADR-001: Initial AuroraPay Platform Stack\n\n"
                "On 2026-01-10, AuroraPay selected MongoDB as the primary database for prod. "
                "AuroraPay launches with a modular monolith architecture style.\n"
                "AuroraPay depends on CheckoutAPI and LedgerService.\n"
                "CheckoutAPI enforces OAuth2/OIDC authentication for external clients. "
                "CheckoutAPI exposes a REST JSON API.\n"
                "LedgerService is owned by Platform Team.\n"
            ),
        },
        {
            "uri": "docs/adr/004-analytics-warehouse.md",
            "title": "ADR-004: Scoped Analytics Warehouse",
            "source_type": "accepted_adr",
            "domain_category": "architecture_decision",
            "source_created_at": "2026-02-01",
            "recorded_at": "2026-02-02T11:30:00Z",
            "raw_content": (
                "# ADR-004: Scoped Analytics Warehouse\n\n"
                "Starting 2026-02-01, AuroraPay uses ClickHouse as the primary database for analytics.\n"
                "AnalyticsPipeline depends on ClickHouse and reads from LedgerService.\n"
            ),
        },
        {
            "uri": "docs/adr/007-postgres-migration.md",
            "title": "ADR-007: Production Migration to PostgreSQL",
            "source_type": "accepted_adr",
            "domain_category": "architecture_decision",
            "source_created_at": "2026-03-01",
            # Deliberately recorded 17 days later to demonstrate Bi-Temporal Backfill (INV-2)
            "recorded_at": "2026-03-18T14:00:00Z",
            "raw_content": (
                "# ADR-007: Production Migration to PostgreSQL\n\n"
                "Effective 2026-03-01, AuroraPay migrated its prod primary database from MongoDB to PostgreSQL for strict ACID ledger guarantees.\n"
                "LedgerService now depends on PostgreSQL for serializable ledger writes.\n"
            ),
        },
        {
            "uri": "docs/runbooks/deploy-2026q1.md",
            "title": "Runbook: CheckoutAPI 2026 Q1 Edge Rollout",
            "source_type": "code_doc",
            "domain_category": "runtime_behavior",
            "source_created_at": "2026-03-25",
            "recorded_at": "2026-03-25T10:00:00Z",
            "raw_content": (
                "# Runbook: CheckoutAPI 2026 Q1 Edge Rollout\n\n"
                "CheckoutAPI rolled out to Fly.io globally in 2026 Q1.\n"
                "CheckoutAPI uses Redis for distributed idempotency locks.\n"
            ),
        },
        {
            "uri": "docs/integrations/payments.md",
            "title": "Payments Integrations & Ownership Guide",
            "source_type": "readme",
            "domain_category": "general",
            "source_created_at": "2026-04-05",
            "recorded_at": "2026-04-05T16:00:00Z",
            "raw_content": (
                "# Payments Integrations & Ownership Guide\n\n"
                "As of 2026-04-05, CheckoutAPI supports integration with Stripe for card acquiring.\n"
                "CheckoutAPI depends on LedgerService for settlement commits.\n"
                "Ownership of CheckoutAPI belongs to Payments Squad.\n"
            ),
        },
        {
            "uri": "meetings/2026-04-12-arch-sync.md",
            "title": "Architecture Sync 2026-04-12",
            "source_type": "meeting_note",
            "domain_category": "architecture_decision",
            "source_created_at": "2026-04-12",
            "recorded_at": "2026-04-12T09:15:00Z",
            "raw_content": (
                "# Architecture Sync 2026-04-12\n\n"
                "In the 2026-04-12 sync, a stakeholder argued AuroraPay uses DuckDB as the prod primary database to cut cloud spend.\n"
            ),
        },
        {
            "uri": "rfcs/rfc-014-zero-trust.md",
            "title": "RFC-014: Zero-Trust Checkout Mesh",
            "source_type": "rfc_draft",
            "domain_category": "architecture_decision",
            "source_created_at": "2026-04-18",
            "recorded_at": "2026-04-18T15:30:00Z",
            "raw_content": (
                "# RFC-014: Zero-Trust Checkout Mesh\n\n"
                "RFC-014 (2026-04-18) proposes replacing OAuth2/OIDC with mTLS as CheckoutAPI's authentication mechanism.\n"
                "TODO: Evaluate gRPC for internal CheckoutAPI calls in 2026 Q3.\n"
            ),
        },
    ]

    with MemoryEngine(
        db_path=db_path,
        llm=_build_demo_llm(),
        embedder=HashEmbeddingProvider(),
    ) as engine:
        ingested = []
        for doc in documents:
            res = await engine.ingest_source(
                namespace=namespace,
                uri=doc["uri"],
                title=doc["title"],
                raw_content=doc["raw_content"],
                source_type=doc["source_type"],  # type: ignore[arg-type]
                domain_category=doc["domain_category"],  # type: ignore[arg-type]
                source_created_at=doc["source_created_at"],
                recorded_at=doc["recorded_at"],
            )
            ingested.append(
                {
                    "uri": doc["uri"],
                    "claims_created": len(res.created_claim_ids),
                    "observations_created": len(res.created_observation_ids),
                    "conflicts_opened": len(res.opened_conflict_ids),
                }
            )

        wiki_res = engine.export_wiki(namespace=namespace, output_dir=wiki_dir, incremental=False)

        # Inject a curated human note into AuroraPay's Living Wiki page to showcase note preservation
        aurorapay_md = wiki_dir / "entities" / "aurorapay.md"
        if aurorapay_md.exists():
            note_block = (
                "- **Architect Review (2026-04-19):** Keep PostgreSQL for `env=prod` OLTP ledger "
                "durability; DuckDB is only suited for offline notebooks, not production writes.\n"
                "- **Runbook Note:** Resolving Inbox conflicts refreshes this page automatically "
                "while preserving everything inside this `human-notes` block.\n"
            )
            text = aurorapay_md.read_text(encoding="utf-8")
            aurorapay_md.write_text(
                text.replace("<!-- /human-notes -->", f"{note_block}<!-- /human-notes -->"),
                encoding="utf-8",
            )

        open_conflicts = engine.list_conflicts(namespace=namespace, statuses=("open", "proposed"))

    return {
        "db_path": str(db_path),
        "wiki_dir": str(wiki_dir),
        "namespace": namespace,
        "documents_ingested": len(ingested),
        "ingest_breakdown": ingested,
        "open_conflicts": [
            {"id": c.conflict_id, "summary": c.summary, "severity": c.severity}
            for c in open_conflicts
        ],
        "wiki_files_written": len(wiki_res.written_files),
    }


def main() -> None:
    summary = asyncio.run(seed_demo())
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
