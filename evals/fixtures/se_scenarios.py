"""Deterministic software-engineering golden fixtures for the 5 Phase 1 eval suites."""

from __future__ import annotations

from dataclasses import dataclass, field

from wikigraph.core.models import DomainCategory, SourceType


@dataclass(frozen=True)
class ExpectedClaimTriple:
    subject: str
    predicate: str
    object_value: str
    qualifiers: dict[str, str] = field(default_factory=dict)


@dataclass(frozen=True)
class ExtractionFixture:
    name: str
    uri: str
    source_type: SourceType
    domain_category: DomainCategory
    raw_content: str
    expected_claims: list[ExpectedClaimTriple]
    expected_observation_count: int = 0


EXTRACTION_FIXTURES: list[ExtractionFixture] = [
    ExtractionFixture(
        name="adr_scoped_databases",
        uri="docs/adr/001-storage.md",
        source_type="accepted_adr",
        domain_category="architecture_decision",
        raw_content=(
            "# ADR-001: Storage Strategy\n\n"
            "WikiGraph adopted SQLite as its primary database for production core in 2026-03-12.\n"
            "WikiGraph uses DuckDB as its primary database for production analytics.\n"
            "Maybe WikiGraph might consider Neo4j as its primary database later.\n"
        ),
        expected_claims=[
            ExpectedClaimTriple(
                subject="WikiGraph",
                predicate="primary_database",
                object_value="SQLite",
                qualifiers={"env": "prod", "component": "core"},
            ),
            ExpectedClaimTriple(
                subject="WikiGraph",
                predicate="primary_database",
                object_value="DuckDB",
                qualifiers={"env": "prod", "component": "analytics"},
            ),
        ],
        expected_observation_count=1,
    ),
    ExtractionFixture(
        name="readme_dependencies",
        uri="README.md",
        source_type="readme",
        domain_category="runtime_behavior",
        raw_content=(
            "# CoreAPI\n\n"
            "CoreAPI uses library FastAPI for HTTP routing.\n"
            "CoreAPI uses library Pydantic for schema validation.\n"
            "CoreAPI depends on AuthService in staging.\n"
            "CoreAPI supports integration with ClaudeCode.\n"
        ),
        expected_claims=[
            ExpectedClaimTriple(
                subject="CoreAPI",
                predicate="uses_library",
                object_value="FastAPI",
            ),
            ExpectedClaimTriple(
                subject="CoreAPI",
                predicate="uses_library",
                object_value="Pydantic",
            ),
            ExpectedClaimTriple(
                subject="CoreAPI",
                predicate="depends_on",
                object_value="AuthService",
                qualifiers={"env": "staging"},
            ),
            ExpectedClaimTriple(
                subject="CoreAPI",
                predicate="supports_integration",
                object_value="ClaudeCode",
            ),
        ],
    ),
    ExtractionFixture(
        name="schedule_release_note",
        uri="meetings/2026-02-01-release.md",
        source_type="meeting_note",
        domain_category="project_schedule",
        raw_content=(
            "# Release Planning\n\n"
            "WikiGraph target release date is 2026 Q2.\n"
            "Open question: BillingService adopted MongoDB as its primary database?\n"
        ),
        expected_claims=[
            ExpectedClaimTriple(
                subject="WikiGraph",
                predicate="target_release_date",
                object_value="2026 Q2",
            )
        ],
        expected_observation_count=1,
    ),
]


# Entity Resolution gold clusters: list of (mention_name, entity_type, gold_cluster_id)
ENTITY_RESOLUTION_FIXTURES: list[tuple[str, str, str]] = [
    # Cluster 1: PostgreSQL
    ("PostgreSQL", "technology", "cluster_pg"),
    ("Postgres", "technology", "cluster_pg"),
    ("PG", "technology", "cluster_pg"),
    # Cluster 2: Authentication Service
    ("Authentication Service", "service", "cluster_auth_svc"),
    ("AuthSvc", "service", "cluster_auth_svc"),
    ("auth-service", "service", "cluster_auth_svc"),
    ("auth_service", "service", "cluster_auth_svc"),
    # Cluster 3: MongoDB
    ("MongoDB", "technology", "cluster_mongo"),
    ("Mongo", "technology", "cluster_mongo"),
    # Cluster 4: Kubernetes
    ("Kubernetes", "technology", "cluster_k8s"),
    ("K8s", "technology", "cluster_k8s"),
    # Cluster 5: WikiGraph
    ("WikiGraph", "project", "cluster_wg"),
    ("wikigraph", "project", "cluster_wg"),
    # Cluster 6: TypeScript
    ("TypeScript", "technology", "cluster_ts"),
    ("TS", "technology", "cluster_ts"),
    # Hard Negative Distractors (each MUST stay in its own distinct cluster!)
    ("Billing Service", "service", "cluster_billing_svc"),
    ("Analytics Service", "service", "cluster_analytics_svc"),
    ("Auth Gateway", "service", "cluster_auth_gw"),
    ("SQLite", "technology", "cluster_sqlite"),
    ("MySQL", "technology", "cluster_mysql"),
    ("Redis", "technology", "cluster_redis"),
    ("Redshift", "technology", "cluster_redshift"),
    ("JavaScript", "technology", "cluster_js"),
    ("Java", "technology", "cluster_java"),
]
