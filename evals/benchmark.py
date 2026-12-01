"""Expanded 110-scenario software-engineering benchmark across all 5 evaluation suites (Phase 4).

Scenario breakdown (110 independent deterministic scenarios):
1. Extraction Benchmark:          20 scenarios (ADRs, READMEs, code docs, meetings, speculative observations)
2. Entity Resolution Benchmark:   25 scenarios (alias clusters, abbreviations, camelCase/snake_case, hard negatives)
3. Temporal Reasoning Benchmark:  20 scenarios (bi-temporal backfill, fuzzy bounds, strict vs plausible, INV-3)
4. Contradiction Detection:       28 scenarios (SUPERSEDE / CONFLICT / COEXIST_REFINE / CORROBORATE + authority)
5. Provenance & Safety Benchmark: 17 scenarios (verbatim grounding, cascade tombstones, 7-surface leak audit incl. Wiki)
"""

from __future__ import annotations

import tempfile
import time
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from evals.fixtures.se_scenarios import ExpectedClaimTriple, ExtractionFixture
from evals.suites.contradiction_eval import CLASSES, ContradictionScenario
from wikigraph.core.engine import MemoryEngine
from wikigraph.core.models import (
    CandidateClaim,
    EntityMention,
    ExtractionResult,
)
from wikigraph.core.registry import normalize_alias, normalize_predicate, normalize_qualifiers
from wikigraph.llm.base import HashEmbeddingProvider, HeuristicLLMProvider, ScriptedLLMProvider

# ------------------------------------------------------------------
# 1. Extraction Benchmark (20 scenarios)
# ------------------------------------------------------------------


def build_extraction_benchmark_fixtures() -> list[ExtractionFixture]:
    fixtures: list[ExtractionFixture] = [
        ExtractionFixture(
            name="b01_adr_core_sqlite",
            uri="docs/adr/001-core-db.md",
            source_type="accepted_adr",
            domain_category="architecture_decision",
            raw_content=(
                "# ADR-001\n\n"
                "AtlasCore adopted SQLite as its primary database for production core in 2026-01-10.\n"
            ),
            expected_claims=[
                ExpectedClaimTriple(
                    "AtlasCore", "primary_database", "SQLite", {"env": "prod", "component": "core"}
                )
            ],
        ),
        ExtractionFixture(
            name="b02_adr_dual_scope_db",
            uri="docs/adr/002-analytics.md",
            source_type="accepted_adr",
            domain_category="architecture_decision",
            raw_content=(
                "# ADR-002\n\n"
                "BeaconApp uses PostgreSQL as its primary database for production core.\n"
                "BeaconApp uses DuckDB as its primary database for production analytics.\n"
            ),
            expected_claims=[
                ExpectedClaimTriple(
                    "BeaconApp", "primary_database", "PostgreSQL", {"env": "prod", "component": "core"}
                ),
                ExpectedClaimTriple(
                    "BeaconApp", "primary_database", "DuckDB", {"env": "prod", "component": "analytics"}
                ),
            ],
        ),
        ExtractionFixture(
            name="b03_adr_with_hypothesis",
            uri="docs/adr/003-eval.md",
            source_type="accepted_adr",
            domain_category="architecture_decision",
            raw_content=(
                "CortexAPI adopted PostgreSQL as its primary database in staging.\n"
                "Maybe CortexAPI might consider CockroachDB as its primary database next quarter.\n"
            ),
            expected_claims=[
                ExpectedClaimTriple(
                    "CortexAPI", "primary_database", "PostgreSQL", {"env": "staging"}
                )
            ],
            expected_observation_count=1,
        ),
        ExtractionFixture(
            name="b04_readme_multi_libs",
            uri="services/gateway/README.md",
            source_type="readme",
            domain_category="runtime_behavior",
            raw_content=(
                "# EdgeGateway\n\n"
                "EdgeGateway uses library FastAPI for HTTP routing.\n"
                "EdgeGateway uses library Pydantic for payload models.\n"
                "EdgeGateway uses library httpx for upstream calls.\n"
            ),
            expected_claims=[
                ExpectedClaimTriple("EdgeGateway", "uses_library", "FastAPI"),
                ExpectedClaimTriple("EdgeGateway", "uses_library", "Pydantic"),
                ExpectedClaimTriple("EdgeGateway", "uses_library", "httpx"),
            ],
        ),
        ExtractionFixture(
            name="b05_service_dependencies",
            uri="docs/deps/billing.md",
            source_type="code_doc",
            domain_category="runtime_behavior",
            raw_content=(
                "BillingSvc depends on AuthService in production.\n"
                "BillingSvc depends on LedgerCore in staging.\n"
            ),
            expected_claims=[
                ExpectedClaimTriple("BillingSvc", "depends_on", "AuthService", {"env": "prod"}),
                ExpectedClaimTriple("BillingSvc", "depends_on", "LedgerCore", {"env": "staging"}),
            ],
        ),
        ExtractionFixture(
            name="b06_integrations_list",
            uri="docs/integrations.md",
            source_type="readme",
            domain_category="runtime_behavior",
            raw_content=(
                "WikiGraph supports integration with ClaudeCode.\n"
                "WikiGraph supports integration with Cursor.\n"
                "WikiGraph supports integration with Obsidian.\n"
            ),
            expected_claims=[
                ExpectedClaimTriple("WikiGraph", "supports_integration", "ClaudeCode"),
                ExpectedClaimTriple("WikiGraph", "supports_integration", "Cursor"),
                ExpectedClaimTriple("WikiGraph", "supports_integration", "Obsidian"),
            ],
        ),
        ExtractionFixture(
            name="b07_release_schedule_q1",
            uri="meetings/2026-01-05-q1.md",
            source_type="meeting_note",
            domain_category="project_schedule",
            raw_content="DeltaPlatform target release date is 2026 Q1.\n",
            expected_claims=[
                ExpectedClaimTriple("DeltaPlatform", "target_release_date", "2026 Q1")
            ],
        ),
        ExtractionFixture(
            name="b08_release_schedule_turkish_month",
            uri="meetings/2026-02-01-tr.md",
            source_type="meeting_note",
            domain_category="project_schedule",
            raw_content=(
                "OrionApp adopted PostgreSQL as its primary database in Mart 2026.\n"
                "OrionApp target release date is Nisan 2026.\n"
            ),
            expected_claims=[
                ExpectedClaimTriple("OrionApp", "primary_database", "PostgreSQL"),
                ExpectedClaimTriple("OrionApp", "target_release_date", "Nisan 2026"),
            ],
        ),
        ExtractionFixture(
            name="b09_observation_only_open_question",
            uri="meetings/open-q.md",
            source_type="meeting_note",
            domain_category="architecture_decision",
            raw_content=(
                "Open question: NovaSearch adopted ClickHouse as its primary database?\n"
                "Hypothesis: NovaSearch might uses DuckDB as its primary database for analytics.\n"
            ),
            expected_claims=[],
            expected_observation_count=2,
        ),
        ExtractionFixture(
            name="b10_todo_observation_routing",
            uri="notes/agent-draft.md",
            source_type="agent_note",
            domain_category="architecture_decision",
            raw_content=(
                "PulseEngine uses library NetworkX for graph traversal.\n"
                "TODO: PulseEngine considering TiDB as its primary database.\n"
            ),
            expected_claims=[
                ExpectedClaimTriple("PulseEngine", "uses_library", "NetworkX"),
            ],
            expected_observation_count=1,
        ),
        ExtractionFixture(
            name="b11_migration_statement",
            uri="docs/adr/011-migrate.md",
            source_type="accepted_adr",
            domain_category="architecture_decision",
            raw_content=(
                "# ADR-011: Database Migration\n\n"
                "QuantumAPI migrated to PostgreSQL as its primary database on 2026-03-01.\n"
            ),
            expected_claims=[
                ExpectedClaimTriple("QuantumAPI", "primary_database", "PostgreSQL")
            ],
        ),
        ExtractionFixture(
            name="b12_switched_staging_core",
            uri="docs/adr/012-staging.md",
            source_type="accepted_adr",
            domain_category="architecture_decision",
            raw_content=(
                "HeliosCore switched to SQLite as its primary database for staging core in 2026 Q2.\n"
            ),
            expected_claims=[
                ExpectedClaimTriple(
                    "HeliosCore",
                    "primary_database",
                    "SQLite",
                    {"env": "staging", "component": "core"},
                )
            ],
        ),
        ExtractionFixture(
            name="b13_code_doc_mixed_facts",
            uri="src/worker/README.md",
            source_type="code_doc",
            domain_category="runtime_behavior",
            raw_content=(
                "# JobWorker\n\n"
                "JobWorker uses library Celery for async execution.\n"
                "JobWorker depends on RedisCluster in production.\n"
                "JobWorker supports integration with Prometheus.\n"
            ),
            expected_claims=[
                ExpectedClaimTriple("JobWorker", "uses_library", "Celery"),
                ExpectedClaimTriple("JobWorker", "depends_on", "RedisCluster", {"env": "prod"}),
                ExpectedClaimTriple("JobWorker", "supports_integration", "Prometheus"),
            ],
        ),
        ExtractionFixture(
            name="b14_analytics_component_lib",
            uri="docs/analytics.md",
            source_type="code_doc",
            domain_category="runtime_behavior",
            raw_content=(
                "MetricHub uses DuckDB as its primary database for analytics.\n"
                "MetricHub uses library Polars for analytics transforms.\n"
            ),
            expected_claims=[
                ExpectedClaimTriple(
                    "MetricHub", "primary_database", "DuckDB", {"component": "analytics"}
                ),
                ExpectedClaimTriple(
                    "MetricHub", "uses_library", "Polars", {"component": "analytics"}
                ),
            ],
        ),
        ExtractionFixture(
            name="b15_hyphenated_service_names",
            uri="docs/arch/order-svc.md",
            source_type="accepted_adr",
            domain_category="architecture_decision",
            raw_content=(
                "Order-Engine adopted PostgreSQL as its primary database in production.\n"
                "Order-Engine depends on Payment-Hub in production.\n"
            ),
            expected_claims=[
                ExpectedClaimTriple(
                    "Order-Engine", "primary_database", "PostgreSQL", {"env": "prod"}
                ),
                ExpectedClaimTriple(
                    "Order-Engine", "depends_on", "Payment-Hub", {"env": "prod"}
                ),
            ],
        ),
        ExtractionFixture(
            name="b16_two_word_project_name",
            uri="docs/adr/016-search.md",
            source_type="accepted_adr",
            domain_category="architecture_decision",
            raw_content=(
                "Search Indexer uses SQLite as its primary database for core.\n"
                "Search Indexer target release date is 2026-09-15.\n"
            ),
            expected_claims=[
                ExpectedClaimTriple(
                    "Search Indexer", "primary_database", "SQLite", {"component": "core"}
                ),
                ExpectedClaimTriple("Search Indexer", "target_release_date", "2026-09-15"),
            ],
        ),
        ExtractionFixture(
            name="b17_headings_ignored",
            uri="docs/headings.md",
            source_type="readme",
            domain_category="runtime_behavior",
            raw_content=(
                "# VaultApp uses FakeDB as its primary database\n"
                "## VaultApp depends on IgnoredSvc\n\n"
                "VaultApp uses SQLite as its primary database.\n"
            ),
            expected_claims=[
                ExpectedClaimTriple("VaultApp", "primary_database", "SQLite")
            ],
        ),
        ExtractionFixture(
            name="b18_multi_env_dependencies",
            uri="docs/deps-matrix.md",
            source_type="code_doc",
            domain_category="runtime_behavior",
            raw_content=(
                "PortalUI depends on EdgeAPI in staging.\n"
                "PortalUI depends on ProdGateway in production.\n"
            ),
            expected_claims=[
                ExpectedClaimTriple("PortalUI", "depends_on", "EdgeAPI", {"env": "staging"}),
                ExpectedClaimTriple("PortalUI", "depends_on", "ProdGateway", {"env": "prod"}),
            ],
        ),
        ExtractionFixture(
            name="b19_eval_date_month_english",
            uri="docs/adr/019-march.md",
            source_type="accepted_adr",
            domain_category="architecture_decision",
            raw_content=(
                "VectorVault adopted DuckDB as its primary database for analytics in March 2026.\n"
                "VectorVault supports integration with Ollama.\n"
            ),
            expected_claims=[
                ExpectedClaimTriple(
                    "VectorVault", "primary_database", "DuckDB", {"component": "analytics"}
                ),
                ExpectedClaimTriple("VectorVault", "supports_integration", "Ollama"),
            ],
        ),
        ExtractionFixture(
            name="b20_mixed_claims_and_speculation",
            uri="meetings/2026-04-02-arch.md",
            source_type="meeting_note",
            domain_category="project_schedule",
            raw_content=(
                "ChronicleSvc target release date is 2026 Q4.\n"
                "ChronicleSvc uses library Typer for CLI commands.\n"
                "Considering ChronicleSvc evaluating SurrealDB as its primary database.\n"
            ),
            expected_claims=[
                ExpectedClaimTriple("ChronicleSvc", "target_release_date", "2026 Q4"),
                ExpectedClaimTriple("ChronicleSvc", "uses_library", "Typer"),
            ],
            expected_observation_count=1,
        ),
    ]
    return fixtures


async def run_extraction_benchmark() -> dict[str, Any]:
    t0 = time.perf_counter()
    fixtures = build_extraction_benchmark_fixtures()
    tp = fp = fn = 0
    qual_total = qual_correct = 0
    obs_passed = 0

    for fx in fixtures:
        with MemoryEngine(
            llm=HeuristicLLMProvider(),
            embedder=HashEmbeddingProvider(),
        ) as engine:
            res = await engine.ingest_source(
                namespace=f"bench_ext_{fx.name}",
                uri=fx.uri,
                title=fx.name,
                raw_content=fx.raw_content,
                source_type=fx.source_type,
                domain_category=fx.domain_category,
            )
            q = await engine.query_memory(namespace=f"bench_ext_{fx.name}", query="")
            if len(res.created_observation_ids) == fx.expected_observation_count:
                obs_passed += 1

            pred_map = {
                (
                    normalize_alias(c.subject.canonical_name),
                    normalize_predicate(c.predicate),
                    normalize_alias(c.object.value),
                ): normalize_qualifiers(c.qualifiers)
                for c in q.claims
            }
            gold_map = {
                (
                    normalize_alias(g.subject),
                    normalize_predicate(g.predicate),
                    normalize_alias(g.object_value),
                ): normalize_qualifiers(g.qualifiers)
                for g in fx.expected_claims
            }

            for gk, g_quals in gold_map.items():
                if gk in pred_map:
                    tp += 1
                    qual_total += 1
                    if pred_map[gk] == g_quals:
                        qual_correct += 1
                else:
                    fn += 1
            for pk in pred_map:
                if pk not in gold_map:
                    fp += 1

    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0
    qual_acc = qual_correct / qual_total if qual_total > 0 else 1.0
    elapsed_ms = round((time.perf_counter() - t0) * 1000, 2)

    return {
        "suite": "extraction",
        "scale": "benchmark",
        "scenarios": len(fixtures),
        "duration_ms": elapsed_ms,
        "passed": f1 >= 0.85 and qual_acc >= 0.85,
        "thresholds": {"f1_min": 0.85, "qualifier_accuracy_min": 0.85},
        "metrics": {
            "tp": tp,
            "fp": fp,
            "fn": fn,
            "precision": round(precision, 4),
            "recall": round(recall, 4),
            "f1": round(f1, 4),
            "qualifier_accuracy": round(qual_acc, 4),
            "observation_routing_accuracy": round(obs_passed / len(fixtures), 4),
        },
    }


# ------------------------------------------------------------------
# 2. Entity Resolution Benchmark (25 scenarios / 56 mentions)
# ------------------------------------------------------------------


@dataclass(frozen=True)
class ERClusterScenario:
    scenario_id: str
    entity_type: str
    mentions: tuple[str, ...]


def build_er_benchmark_scenarios() -> list[ERClusterScenario]:
    return [
        # 13 positive alias/abbreviation/acronym clusters
        ERClusterScenario("er01_postgresql", "technology", ("PostgreSQL", "Postgres", "PG")),
        ERClusterScenario(
            "er02_auth_service",
            "service",
            ("Authentication Service", "AuthSvc", "auth-service", "auth_service"),
        ),
        ERClusterScenario("er03_mongodb", "technology", ("MongoDB", "Mongo")),
        ERClusterScenario("er04_kubernetes", "technology", ("Kubernetes", "K8s")),
        ERClusterScenario("er05_typescript", "technology", ("TypeScript", "TS")),
        ERClusterScenario("er06_javascript", "technology", ("JavaScript", "JS")),
        ERClusterScenario("er07_python", "technology", ("Python", "py")),
        ERClusterScenario("er08_sqlite", "technology", ("SQLite", "sqlite3")),
        ERClusterScenario("er09_gcp", "technology", ("Google Cloud Platform", "GCP")),
        ERClusterScenario("er10_aws", "technology", ("Amazon Web Services", "AWS")),
        ERClusterScenario(
            "er11_api_gateway", "service", ("API Gateway", "ApiGw", "api-gateway", "api_gateway")
        ),
        ERClusterScenario(
            "er12_config_manager",
            "service",
            ("Configuration Manager", "CfgMgr", "config-manager"),
        ),
        ERClusterScenario(
            "er13_db_repo",
            "service",
            ("Database Repository", "DbRepo", "database-repository"),
        ),
        ERClusterScenario(
            "er14_infra_mgr",
            "service",
            ("Infrastructure Manager", "InfraMgr", "infrastructure_manager"),
        ),
        ERClusterScenario(
            "er15_docs_svc",
            "service",
            ("Documentation Service", "DocsSvc", "docs-service"),
        ),
        # 10 hard-negative distractor clusters (must NEVER merge with any other cluster!)
        ERClusterScenario("er16_billing_svc", "service", ("Billing Service", "billing-service")),
        ERClusterScenario("er17_analytics_svc", "service", ("Analytics Service",)),
        ERClusterScenario("er18_auth_gateway", "service", ("Auth Gateway",)),
        ERClusterScenario("er19_payment_svc", "service", ("Payment Service",)),
        ERClusterScenario("er20_mysql", "technology", ("MySQL",)),
        ERClusterScenario("er21_redis", "technology", ("Redis",)),
        ERClusterScenario("er22_redshift", "technology", ("Redshift",)),
        ERClusterScenario("er23_duckdb", "technology", ("DuckDB",)),
        ERClusterScenario("er24_java", "technology", ("Java",)),
        ERClusterScenario("er25_kafka", "technology", ("Apache Kafka",)),
    ]


async def run_entity_resolution_benchmark() -> dict[str, Any]:
    t0 = time.perf_counter()
    scenarios = build_er_benchmark_scenarios()
    assigned: list[tuple[str, str, str]] = []

    with MemoryEngine(
        llm=ScriptedLLMProvider(),
        embedder=HashEmbeddingProvider(),
    ) as engine:
        ns = engine.store.ensure_namespace("bench_er")
        for sc in scenarios:
            for name in sc.mentions:
                resolved = await engine.resolver.resolve(
                    namespace_id=ns.id,
                    mention=EntityMention(name=name, entity_type=sc.entity_type),
                )
                assigned.append((name, resolved.entity.id, sc.scenario_id))

    n = len(assigned)
    same_gold_total = same_gold_merged = 0
    diff_gold_total = false_merges = 0
    false_merge_examples: list[tuple[str, str]] = []

    for i in range(n):
        for j in range(i + 1, n):
            m1, p1, g1 = assigned[i]
            m2, p2, g2 = assigned[j]
            if g1 == g2:
                same_gold_total += 1
                if p1 == p2:
                    same_gold_merged += 1
            else:
                diff_gold_total += 1
                if p1 == p2:
                    false_merges += 1
                    false_merge_examples.append((m1, m2))

    by_pred: dict[str, list[str]] = defaultdict(list)
    for _, pred_id, gold in assigned:
        by_pred[pred_id].append(gold)
    purity = sum(Counter(g).most_common(1)[0][1] for g in by_pred.values()) / n if n else 1.0
    false_merge_rate = false_merges / diff_gold_total if diff_gold_total else 0.0
    true_merge_recall = same_gold_merged / same_gold_total if same_gold_total else 1.0
    elapsed_ms = round((time.perf_counter() - t0) * 1000, 2)

    return {
        "suite": "entity_resolution",
        "scale": "benchmark",
        "scenarios": len(scenarios),
        "duration_ms": elapsed_ms,
        "passed": false_merge_rate <= 0.02 and purity >= 0.95 and true_merge_recall >= 0.90,
        "thresholds": {
            "false_merge_rate_max": 0.02,
            "cluster_purity_min": 0.95,
            "true_merge_recall_min": 0.90,
        },
        "metrics": {
            "total_mentions": n,
            "gold_clusters": len(scenarios),
            "predicted_clusters": len(by_pred),
            "cluster_purity": round(purity, 4),
            "true_merge_recall": round(true_merge_recall, 4),
            "false_merges": false_merges,
            "false_merge_rate": round(false_merge_rate, 6),
            "false_merge_examples": false_merge_examples,
        },
    }


# ------------------------------------------------------------------
# 3. Temporal Reasoning Benchmark (20 scenarios)
# ------------------------------------------------------------------


async def run_temporal_benchmark() -> dict[str, Any]:
    t0 = time.perf_counter()
    checks_passed = 0
    checks_total = 0
    invented_checks = 0
    invented_violations = 0
    scenario_count = 0

    def check(cond: bool) -> None:
        nonlocal checks_passed, checks_total
        checks_total += 1
        if cond:
            checks_passed += 1

    # Part A: 6 bi-temporal backfill scenarios (different valid_at x known_at axes)
    backfill_cases = [
        ("SvcT1", "MongoDB", "PostgreSQL", "2026-01-05", "2026-01-05T10:00:00Z", "2026-03-01", "2026-03-20T10:00:00Z", "2026-03-10", "2026-03-12T00:00:00Z", "2026-03-25T00:00:00Z"),
        ("SvcT2", "MySQL", "SQLite", "2025-11-01", "2025-11-02T09:00:00Z", "2026-01-15", "2026-02-01T09:00:00Z", "2026-01-20", "2026-01-22T00:00:00Z", "2026-02-10T00:00:00Z"),
        ("SvcT3", "Redis", "Valkey", "2026-02-01", "2026-02-01T08:00:00Z", "2026-04-01", "2026-04-15T08:00:00Z", "2026-04-05", "2026-04-10T00:00:00Z", "2026-04-20T00:00:00Z"),
        ("SvcT4", "Heroku", "Fly.io", "2025-09-01", "2025-09-01T12:00:00Z", "2026-01-10", "2026-01-30T12:00:00Z", "2026-01-15", "2026-01-20T00:00:00Z", "2026-02-05T00:00:00Z"),
        ("SvcT5", "REST", "gRPC", "2026-01-10", "2026-01-10T08:00:00Z", "2026-05-01", "2026-05-20T08:00:00Z", "2026-05-10", "2026-05-12T00:00:00Z", "2026-05-25T00:00:00Z"),
        ("SvcT6", "SessionCookie", "OAuth2", "2026-01-01", "2026-01-02T00:00:00Z", "2026-06-01", "2026-06-18T00:00:00Z", "2026-06-05", "2026-06-10T00:00:00Z", "2026-06-25T00:00:00Z"),
    ]
    pred_cycle = [
        "primary_database",
        "primary_database",
        "primary_database",
        "deployment_platform",
        "api_protocol",
        "auth_mechanism",
    ]

    for idx, (svc, old_v, new_v, d1, r1, d2, r2, probe_valid, known_before, known_after) in enumerate(
        backfill_cases
    ):
        scenario_count += 1
        pred = pred_cycle[idx]
        q1_txt = f"{svc} adopted {old_v} on {d1}."
        q2_txt = f"{svc} migrated to {new_v} on {d2}."
        llm = ScriptedLLMProvider(
            responses_by_substring={
                q1_txt: ExtractionResult(
                    claims=[
                        CandidateClaim(
                            subject=svc,
                            predicate=pred,
                            object_value=old_v,
                            statement=q1_txt,
                            domain_category="architecture_decision",
                            raw_valid_from=d1,
                            verbatim_quote=q1_txt,
                        )
                    ]
                ),
                q2_txt: ExtractionResult(
                    claims=[
                        CandidateClaim(
                            subject=svc,
                            predicate=pred,
                            object_value=new_v,
                            statement=q2_txt,
                            domain_category="architecture_decision",
                            raw_valid_from=d2,
                            verbatim_quote=q2_txt,
                        )
                    ]
                ),
            }
        )
        with MemoryEngine(llm=llm, embedder=HashEmbeddingProvider()) as engine:
            ns = f"bench_t_bf_{idx}"
            await engine.ingest_source(
                namespace=ns,
                uri="adr1.md",
                title="ADR1",
                raw_content=q1_txt,
                source_type="accepted_adr",
                domain_category="architecture_decision",
                source_created_at=d1,
                recorded_at=r1,
            )
            await engine.ingest_source(
                namespace=ns,
                uri="adr2.md",
                title="ADR2",
                raw_content=q2_txt,
                source_type="accepted_adr",
                domain_category="architecture_decision",
                source_created_at=d2,
                recorded_at=r2,
            )
            # Before late ingestion, system still believed old_v at probe_valid
            res_before = await engine.query_as_of(
                namespace=ns, predicate=pred, valid_at=probe_valid, known_at=known_before
            )
            check([c.object.value for c in res_before.claims] == [old_v])
            # After late ingestion, system knows new_v was already valid at probe_valid
            res_after = await engine.query_as_of(
                namespace=ns, predicate=pred, valid_at=probe_valid, known_at=known_after
            )
            check([c.object.value for c in res_after.claims] == [new_v])

    # Part B: 8 fuzzy-bound scenarios (quarters, English/Turkish months, year-only, YYYY-MM)
    fuzzy_cases = [
        ("2026 Q1", "quarter", "2026-01-01T00:00:00.000000Z", "2026-04-01T00:00:00.000000Z", "2026-02-15", "2026-04-15"),
        ("2026 Q2", "quarter", "2026-04-01T00:00:00.000000Z", "2026-07-01T00:00:00.000000Z", "2026-05-15", "2026-07-15"),
        ("Q3 2026", "quarter", "2026-07-01T00:00:00.000000Z", "2026-10-01T00:00:00.000000Z", "2026-08-10", "2026-10-15"),
        ("2026 Q4", "quarter", "2026-10-01T00:00:00.000000Z", "2027-01-01T00:00:00.000000Z", "2026-11-10", "2027-01-15"),
        ("March 2026", "month", "2026-03-01T00:00:00.000000Z", "2026-04-01T00:00:00.000000Z", "2026-03-15", "2026-04-10"),
        ("Mart 2026", "month", "2026-03-01T00:00:00.000000Z", "2026-04-01T00:00:00.000000Z", "2026-03-20", "2026-04-05"),
        ("2026-06", "month", "2026-06-01T00:00:00.000000Z", "2026-07-01T00:00:00.000000Z", "2026-06-15", "2026-07-10"),
        ("2026", "year", "2026-01-01T00:00:00.000000Z", "2027-01-01T00:00:00.000000Z", "2026-06-15", "2027-02-01"),
    ]

    for idx, (raw_expr, exp_prec, exp_start, exp_end, inside_dt, after_dt) in enumerate(fuzzy_cases):
        scenario_count += 1
        quote = f"FuzzySvc{idx} deployed on Fly.io in {raw_expr}."
        llm = ScriptedLLMProvider(
            responses_by_substring={
                quote: ExtractionResult(
                    claims=[
                        CandidateClaim(
                            subject=f"FuzzySvc{idx}",
                            predicate="deployment_platform",
                            object_value="Fly.io",
                            statement=quote,
                            raw_valid_from=raw_expr,
                            verbatim_quote=quote,
                        )
                    ]
                )
            }
        )
        with MemoryEngine(llm=llm, embedder=HashEmbeddingProvider()) as engine:
            ns = f"bench_t_fz_{idx}"
            ing = await engine.ingest_source(
                namespace=ns,
                uri="deploy.md",
                title="Deploy",
                raw_content=quote,
                source_type="code_doc",
                recorded_at="2026-01-01T00:00:00Z",
            )
            ver = engine.store.get_current_claim_version(ing.created_claim_ids[0])
            assert ver is not None
            invented_checks += 1
            if not (
                ver.valid_from.precision == exp_prec
                and ver.valid_from.normalized_start == exp_start
                and ver.valid_from.normalized_end == exp_end
            ):
                invented_violations += 1

            # Inside fuzzy window -> plausible returns 'plausible', strict excludes
            qp = await engine.query_as_of(
                namespace=ns,
                predicate="deployment_platform",
                valid_at=inside_dt,
                known_at="2027-03-01T00:00:00Z",
                overlap_mode="plausible",
            )
            qs = await engine.query_as_of(
                namespace=ns,
                predicate="deployment_platform",
                valid_at=inside_dt,
                known_at="2027-03-01T00:00:00Z",
                overlap_mode="strict",
            )
            qa = await engine.query_as_of(
                namespace=ns,
                predicate="deployment_platform",
                valid_at=after_dt,
                known_at="2027-03-01T00:00:00Z",
                overlap_mode="strict",
            )
            check(len(qp.claims) == 1 and qp.claims[0].temporal.certainty == "plausible")
            check(len(qs.claims) == 0)
            check(len(qa.claims) == 1 and qa.claims[0].temporal.certainty == "certain")

    # Part C: 6 no-invented-date (INV-3) scenarios (present-tense & vague language)
    vague_cases: list[tuple[str, str | None]] = [
        ("present_tense_none", None),
        ("vague_next_year", "sometime next year"),
        ("vague_soon", "soon"),
        ("vague_tbd", "TBD"),
        ("vague_turkish", "yakında"),
        ("vague_later", "later this cycle"),
    ]
    for idx, (label, raw_vf) in enumerate(vague_cases):
        scenario_count += 1
        quote = f"UndatedSvc{idx} uses OAuth2 ({label})."
        llm = ScriptedLLMProvider(
            responses_by_substring={
                quote: ExtractionResult(
                    claims=[
                        CandidateClaim(
                            subject=f"UndatedSvc{idx}",
                            predicate="auth_mechanism",
                            object_value="OAuth2",
                            statement=quote,
                            raw_valid_from=raw_vf,
                            verbatim_quote=quote,
                        )
                    ]
                )
            }
        )
        with MemoryEngine(llm=llm, embedder=HashEmbeddingProvider()) as engine:
            ns = f"bench_t_vg_{idx}"
            ing = await engine.ingest_source(
                namespace=ns,
                uri="auth.md",
                title="Auth",
                raw_content=quote,
                source_type="accepted_adr",
                source_created_at="2026-02-20",
                recorded_at="2026-02-20T10:00:00Z",
            )
            ver = engine.store.get_current_claim_version(ing.created_claim_ids[0])
            assert ver is not None
            invented_checks += 1
            if not (
                ver.valid_from.precision == "unknown"
                and ver.valid_from.normalized_start is None
                and ver.valid_from.normalized_end is None
                and ver.observed_at == "2026-02-20T00:00:00.000000Z"
            ):
                invented_violations += 1

            qp = await engine.query_as_of(
                namespace=ns,
                predicate="auth_mechanism",
                valid_at="2026-03-10",
                known_at="2026-04-01T00:00:00Z",
                overlap_mode="plausible",
            )
            qs = await engine.query_as_of(
                namespace=ns,
                predicate="auth_mechanism",
                valid_at="2026-03-10",
                known_at="2026-04-01T00:00:00Z",
                overlap_mode="strict",
            )
            check(len(qp.claims) == 1 and qp.claims[0].temporal.certainty == "observed_only")
            check(len(qs.claims) == 0)

    as_of_acc = checks_passed / checks_total if checks_total else 0.0
    invented_rate = invented_violations / invented_checks if invented_checks else 0.0
    elapsed_ms = round((time.perf_counter() - t0) * 1000, 2)

    return {
        "suite": "temporal_reasoning",
        "scale": "benchmark",
        "scenarios": scenario_count,
        "duration_ms": elapsed_ms,
        "passed": invented_rate == 0.0 and as_of_acc >= 0.95,
        "thresholds": {"invented_date_rate_max": 0.0, "as_of_accuracy_min": 0.95},
        "metrics": {
            "as_of_checks_passed": checks_passed,
            "as_of_checks_total": checks_total,
            "as_of_accuracy": round(as_of_acc, 4),
            "invented_date_checks": invented_checks,
            "invented_date_violations": invented_violations,
            "invented_date_rate": round(invented_rate, 4),
        },
    }


# ------------------------------------------------------------------
# 4. Contradiction Detection Benchmark (28 scenarios)
# ------------------------------------------------------------------


def _mk_claim(
    subj: str,
    pred: str,
    obj: str,
    *,
    is_entity: bool = True,
    quals: dict[str, str] | None = None,
    domain: Any = None,
    vf: str | None = None,
    vu: str | None = None,
    quote: str | None = None,
) -> CandidateClaim:
    q = quote or f"{subj} {pred} {obj} ({quals or 'default'})."
    return CandidateClaim(
        subject=subj,
        predicate=pred,
        object_value=obj,
        object_is_entity=is_entity,
        qualifiers=quals or {},
        domain_category=domain,
        statement=q,
        raw_valid_from=vf,
        raw_valid_until=vu,
        verbatim_quote=q,
    )


def build_contradiction_benchmark_scenarios() -> list[ContradictionScenario]:
    return [
        # --- SUPERSEDE (7 scenarios) ---
        ContradictionScenario(
            "c01_adr_db_migration", "SUPERSEDE",
            "accepted_adr", "architecture_decision", "2026-01-10",
            _mk_claim("S01", "primary_database", "MongoDB", vf="2026-01-10"),
            "accepted_adr", "architecture_decision", "2026-03-15",
            _mk_claim("S01", "primary_database", "PostgreSQL", vf="2026-03-15"),
        ),
        ContradictionScenario(
            "c02_runtime_code_outranks_adr", "SUPERSEDE",
            "accepted_adr", "runtime_behavior", "2026-01-10",
            _mk_claim("S02", "api_protocol", "REST", is_entity=False, domain="runtime_behavior", vf="2026-01-10"),
            "code_doc", "runtime_behavior", "2026-02-20",
            _mk_claim("S02", "api_protocol", "gRPC", is_entity=False, domain="runtime_behavior", vf="2026-02-20"),
        ),
        ContradictionScenario(
            "c03_schedule_meeting_outranks_adr", "SUPERSEDE",
            "accepted_adr", "project_schedule", "2026-01-05",
            _mk_claim("S03", "target_release_date", "2026-04-01", is_entity=False, domain="project_schedule", vf="2026-01-05"),
            "meeting_note", "project_schedule", "2026-02-10",
            _mk_claim("S03", "target_release_date", "2026-06-01", is_entity=False, domain="project_schedule", vf="2026-02-10"),
        ),
        ContradictionScenario(
            "c04_code_doc_outranks_readme_runtime", "SUPERSEDE",
            "readme", "runtime_behavior", "2026-01-12",
            _mk_claim("S04", "deployment_platform", "Heroku", domain="runtime_behavior", vf="2026-01-12"),
            "code_doc", "runtime_behavior", "2026-02-28",
            _mk_claim("S04", "deployment_platform", "Kubernetes", domain="runtime_behavior", vf="2026-02-28"),
        ),
        ContradictionScenario(
            "c05_scoped_prod_core_supersede", "SUPERSEDE",
            "accepted_adr", "architecture_decision", "2026-01-01",
            _mk_claim("S05", "primary_database", "MySQL", quals={"env": "prod", "component": "core"}, vf="2026-01-01"),
            "accepted_adr", "architecture_decision", "2026-04-01",
            _mk_claim("S05", "primary_database", "PostgreSQL", quals={"env": "prod", "component": "core"}, vf="2026-04-01"),
        ),
        ContradictionScenario(
            "c06_auth_adr_upgrade", "SUPERSEDE",
            "accepted_adr", "architecture_decision", "2025-10-01",
            _mk_claim("S06", "auth_mechanism", "APIKey", vf="2025-10-01"),
            "accepted_adr", "architecture_decision", "2026-02-01",
            _mk_claim("S06", "auth_mechanism", "OIDC", vf="2026-02-01"),
        ),
        ContradictionScenario(
            "c07_owner_handover", "SUPERSEDE",
            "accepted_adr", "architecture_decision", "2026-01-01",
            _mk_claim("S07", "owner", "CoreTeam", vf="2026-01-01"),
            "accepted_adr", "architecture_decision", "2026-03-01",
            _mk_claim("S07", "owner", "PlatformTeam", vf="2026-03-01"),
        ),
        # --- CONFLICT (7 scenarios) ---
        ContradictionScenario(
            "c08_meeting_cannot_override_adr", "CONFLICT",
            "accepted_adr", "architecture_decision", "2026-01-10",
            _mk_claim("S08", "primary_database", "SQLite", vf="2026-01-10"),
            "meeting_note", "architecture_decision", "2026-03-28",
            _mk_claim("S08", "primary_database", "DuckDB", vf="2026-03-28"),
        ),
        ContradictionScenario(
            "c09_agent_note_cannot_override_adr", "CONFLICT",
            "accepted_adr", "architecture_decision", "2026-01-10",
            _mk_claim("S09", "auth_mechanism", "OAuth2", vf="2026-01-10"),
            "agent_note", "architecture_decision", "2026-04-01",
            _mk_claim("S09", "auth_mechanism", "BasicAuth", vf="2026-04-01"),
        ),
        ContradictionScenario(
            "c10_readme_cannot_override_adr", "CONFLICT",
            "accepted_adr", "architecture_decision", "2026-01-10",
            _mk_claim("S10", "architecture_style", "modular_monolith", is_entity=False, vf="2026-01-10"),
            "readme", "architecture_decision", "2026-03-10",
            _mk_claim("S10", "architecture_style", "microservices", is_entity=False, vf="2026-03-10"),
        ),
        ContradictionScenario(
            "c11_fuzzy_q1_overlap_conflict", "CONFLICT",
            "accepted_adr", "architecture_decision", "2026-01-15",
            _mk_claim("S11", "primary_database", "PostgreSQL", vf="2026 Q1"),
            "accepted_adr", "architecture_decision", "2026-02-15",
            _mk_claim("S11", "primary_database", "MySQL", vf="2026-02-15"),
        ),
        ContradictionScenario(
            "c12_undated_equal_authority_clash", "CONFLICT",
            "readme", "architecture_decision", None,
            _mk_claim("S12", "architecture_style", "monolith", is_entity=False),
            "readme", "architecture_decision", None,
            _mk_claim("S12", "architecture_style", "event_driven", is_entity=False),
        ),
        ContradictionScenario(
            "c13_agent_note_cannot_override_code_doc", "CONFLICT",
            "code_doc", "runtime_behavior", "2026-02-01",
            _mk_claim("S13", "api_protocol", "GraphQL", is_entity=False, domain="runtime_behavior", vf="2026-02-01"),
            "agent_note", "runtime_behavior", "2026-03-01",
            _mk_claim("S13", "api_protocol", "SOAP", is_entity=False, domain="runtime_behavior", vf="2026-03-01"),
        ),
        ContradictionScenario(
            "c14_same_day_adr_disagreement", "CONFLICT",
            "accepted_adr", "architecture_decision", "2026-03-10",
            _mk_claim("S14", "primary_database", "SQLite", vf="2026-03-10"),
            "accepted_adr", "architecture_decision", "2026-03-10",
            _mk_claim("S14", "primary_database", "PostgreSQL", vf="2026-03-10"),
        ),
        # --- COEXIST_REFINE (8 scenarios) ---
        ContradictionScenario(
            "c15_prod_vs_staging_db", "COEXIST_REFINE",
            "accepted_adr", "architecture_decision", "2026-01-10",
            _mk_claim("S15", "primary_database", "PostgreSQL", quals={"env": "prod"}),
            "accepted_adr", "architecture_decision", "2026-02-10",
            _mk_claim("S15", "primary_database", "SQLite", quals={"env": "staging"}),
        ),
        ContradictionScenario(
            "c16_core_vs_analytics_db", "COEXIST_REFINE",
            "accepted_adr", "architecture_decision", "2026-01-10",
            _mk_claim("S16", "primary_database", "PostgreSQL", quals={"env": "prod", "component": "core"}),
            "accepted_adr", "architecture_decision", "2026-02-10",
            _mk_claim("S16", "primary_database", "DuckDB", quals={"env": "prod", "component": "analytics"}),
        ),
        ContradictionScenario(
            "c17_web_vs_mobile_auth", "COEXIST_REFINE",
            "accepted_adr", "architecture_decision", "2026-01-10",
            _mk_claim("S17", "auth_mechanism", "Passkeys", quals={"surface": "web"}),
            "accepted_adr", "architecture_decision", "2026-02-10",
            _mk_claim("S17", "auth_mechanism", "BiometricOIDC", quals={"surface": "mobile"}),
        ),
        ContradictionScenario(
            "c18_release_v1_vs_v2_target", "COEXIST_REFINE",
            "meeting_note", "project_schedule", "2026-01-10",
            _mk_claim("S18", "target_release_date", "2026-04-01", is_entity=False, domain="project_schedule", quals={"release": "v1"}),
            "meeting_note", "project_schedule", "2026-02-10",
            _mk_claim("S18", "target_release_date", "2026-09-01", is_entity=False, domain="project_schedule", quals={"release": "v2"}),
        ),
        ContradictionScenario(
            "c19_qualifier_refinement", "COEXIST_REFINE",
            "accepted_adr", "architecture_decision", "2026-01-10",
            _mk_claim("S19", "primary_database", "PostgreSQL", quals={}),
            "code_doc", "architecture_decision", "2026-02-10",
            _mk_claim("S19", "primary_database", "DuckDB", quals={"component": "analytics"}),
        ),
        ContradictionScenario(
            "c20_multi_valued_uses_library", "COEXIST_REFINE",
            "readme", "runtime_behavior", "2026-01-10",
            _mk_claim("S20", "uses_library", "FastAPI"),
            "readme", "runtime_behavior", "2026-01-20",
            _mk_claim("S20", "uses_library", "Pydantic"),
        ),
        ContradictionScenario(
            "c21_multi_valued_depends_on", "COEXIST_REFINE",
            "code_doc", "runtime_behavior", "2026-01-10",
            _mk_claim("S21", "depends_on", "AuthService"),
            "code_doc", "runtime_behavior", "2026-01-20",
            _mk_claim("S21", "depends_on", "BillingService"),
        ),
        ContradictionScenario(
            "c22_multi_valued_integrations", "COEXIST_REFINE",
            "readme", "runtime_behavior", "2026-01-10",
            _mk_claim("S22", "supports_integration", "ClaudeCode"),
            "readme", "runtime_behavior", "2026-01-20",
            _mk_claim("S22", "supports_integration", "Cursor"),
        ),
        # --- CORROBORATE (6 scenarios) ---
        ContradictionScenario(
            "c23_readme_corroborates_adr", "CORROBORATE",
            "accepted_adr", "architecture_decision", "2026-01-10",
            _mk_claim("S23", "primary_database", "SQLite", quote="ADR: S23 uses SQLite."),
            "readme", "architecture_decision", "2026-02-01",
            _mk_claim("S23", "primary_database", "SQLite", quote="README: S23 uses SQLite."),
        ),
        ContradictionScenario(
            "c24_code_doc_corroborates_adr", "CORROBORATE",
            "accepted_adr", "runtime_behavior", "2026-01-10",
            _mk_claim("S24", "api_protocol", "MCP", is_entity=False, quote="ADR: S24 exposes MCP."),
            "code_doc", "runtime_behavior", "2026-02-15",
            _mk_claim("S24", "api_protocol", "MCP", is_entity=False, quote="Code: S24 exposes MCP."),
        ),
        ContradictionScenario(
            "c25_meeting_corroborates_adr", "CORROBORATE",
            "accepted_adr", "architecture_decision", "2026-01-10",
            _mk_claim("S25", "auth_mechanism", "OAuth2", quote="ADR: S25 uses OAuth2."),
            "meeting_note", "architecture_decision", "2026-02-20",
            _mk_claim("S25", "auth_mechanism", "OAuth2", quote="Meeting: S25 uses OAuth2."),
        ),
        ContradictionScenario(
            "c26_agent_corroborates_code_doc", "CORROBORATE",
            "code_doc", "runtime_behavior", "2026-01-10",
            _mk_claim("S26", "deployment_platform", "Fly.io", quote="Doc: S26 runs on Fly.io."),
            "agent_note", "runtime_behavior", "2026-03-01",
            _mk_claim("S26", "deployment_platform", "Fly.io", quote="Agent: S26 runs on Fly.io."),
        ),
        ContradictionScenario(
            "c27_scoped_corroboration", "CORROBORATE",
            "accepted_adr", "architecture_decision", "2026-01-10",
            _mk_claim("S27", "primary_database", "DuckDB", quals={"component": "analytics"}, quote="ADR: S27 analytics uses DuckDB."),
            "code_doc", "architecture_decision", "2026-02-10",
            _mk_claim("S27", "primary_database", "DuckDB", quals={"component": "analytics"}, quote="Code: S27 analytics uses DuckDB."),
        ),
        ContradictionScenario(
            "c28_alias_entity_corroboration", "CORROBORATE",
            "accepted_adr", "architecture_decision", "2026-01-10",
            _mk_claim("S28", "primary_database", "PostgreSQL", quote="ADR: S28 uses PostgreSQL."),
            "readme", "architecture_decision", "2026-02-10",
            _mk_claim("S28", "primary_database", "Postgres", quote="README: S28 uses Postgres."),
        ),
    ]


async def run_contradiction_benchmark() -> dict[str, Any]:
    t0 = time.perf_counter()
    scenarios = build_contradiction_benchmark_scenarios()
    confusion: dict[str, dict[str, int]] = {
        gold: {pred: 0 for pred in CLASSES} for gold in CLASSES
    }
    non_conflict_total = false_conflicts = correct = 0

    for sc in scenarios:
        llm = ScriptedLLMProvider(
            responses_by_substring={
                sc.claim1.verbatim_quote: ExtractionResult(claims=[sc.claim1]),
                sc.claim2.verbatim_quote: ExtractionResult(claims=[sc.claim2]),
            }
        )
        with MemoryEngine(llm=llm, embedder=HashEmbeddingProvider()) as engine:
            await engine.ingest_source(
                namespace=f"bench_c_{sc.name}",
                uri="doc1.md",
                title="Doc 1",
                raw_content=sc.claim1.verbatim_quote,
                source_type=sc.doc1_type,
                domain_category=sc.doc1_domain,
                source_created_at=sc.doc1_date,
                recorded_at="2026-01-15T10:00:00Z",
            )
            res2 = await engine.ingest_source(
                namespace=f"bench_c_{sc.name}",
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
    false_conflict_rate = false_conflicts / non_conflict_total if non_conflict_total else 0.0
    elapsed_ms = round((time.perf_counter() - t0) * 1000, 2)

    return {
        "suite": "contradiction_detection",
        "scale": "benchmark",
        "scenarios": len(scenarios),
        "duration_ms": elapsed_ms,
        "passed": false_conflict_rate <= 0.10 and accuracy >= 0.90,
        "thresholds": {"false_conflict_rate_max": 0.10, "accuracy_min": 0.90},
        "metrics": {
            "scenarios_total": len(scenarios),
            "correct": correct,
            "accuracy": round(accuracy, 4),
            "false_conflicts": false_conflicts,
            "false_conflict_rate": round(false_conflict_rate, 4),
            "confusion_matrix": confusion,
        },
    }


# ------------------------------------------------------------------
# 5. Provenance & Safety Benchmark (17 scenarios)
# ------------------------------------------------------------------


async def run_provenance_safety_benchmark() -> dict[str, Any]:
    t0 = time.perf_counter()
    scenario_count = 0
    direct_total = 0
    direct_grounded = 0
    grounding_verdict_passed = 0
    grounding_verdict_total = 0
    leak_checks = 0
    leak_hits = 0
    structural_checks_passed = 0
    structural_checks_total = 0

    # Part A: 6 Verbatim Grounding Verifier scenarios (exact, multiline, whitespace, hallucinated, paraphrased, injected)
    grounding_cases = [
        ("g01_exact", "CoreSvc uses SQLite in WAL mode.", "CoreSvc uses SQLite in WAL mode.", True),
        ("g02_multiline", "CoreSvc adopted\nPostgreSQL for prod.", "CoreSvc adopted\nPostgreSQL for prod.", True),
        ("g03_whitespace_norm", "CoreSvc   adopted   DuckDB\nfor   analytics.", "CoreSvc adopted DuckDB for analytics.", True),
        ("g04_hallucinated", "CoreSvc uses SQLite in WAL mode.", "CoreSvc runs on bare metal clusters.", False),
        ("g05_paraphrased", "CoreSvc uses SQLite in WAL mode.", "WAL mode SQLite is utilized by CoreSvc.", False),
        ("g06_partial_fabrication", "CoreSvc uses SQLite.", "CoreSvc uses SQLite with 100% zero downtime.", False),
    ]

    for name, raw_doc, quote, should_accept in grounding_cases:
        scenario_count += 1
        grounding_verdict_total += 1
        llm = ScriptedLLMProvider(
            responses_by_substring={
                raw_doc: ExtractionResult(
                    claims=[
                        CandidateClaim(
                            subject="CoreSvc",
                            predicate="primary_database",
                            object_value="SQLite",
                            statement="CoreSvc uses SQLite.",
                            verbatim_quote=quote,
                        )
                    ]
                )
            }
        )
        with MemoryEngine(llm=llm, embedder=HashEmbeddingProvider()) as engine:
            res = await engine.ingest_source(
                namespace=f"bench_p_{name}",
                uri=f"{name}.md",
                title=name,
                raw_content=raw_doc,
                source_type="accepted_adr",
            )
            accepted = len(res.created_claim_ids) == 1
            if accepted == should_accept:
                grounding_verdict_passed += 1

            # Verify every stored direct claim has byte-exact span grounding
            rows = engine.store.conn.execute("SELECT id FROM claims WHERE kind = 'direct'").fetchall()
            for r in rows:
                direct_total += 1
                spans = engine.store.conn.execute(
                    """
                    SELECT es.char_start, es.char_end, es.excerpt, sv.raw_content
                    FROM claim_evidence ce
                    JOIN evidence_spans es ON es.id = ce.evidence_span_id
                    JOIN source_versions sv ON sv.id = es.source_version_id
                    WHERE ce.claim_id = ?
                    """,
                    (r["id"],),
                ).fetchall()
                if spans and all(
                    s["raw_content"] is not None
                    and s["raw_content"][s["char_start"] : s["char_end"]] == s["excerpt"]
                    for s in spans
                ):
                    direct_grounded += 1

    # Part B: 11 Redaction, Cascade Tombstone, Conflict Sanitization & Wiki Zero-Leak Scenarios
    for idx in range(1, 12):
        scenario_count += 1
        secret = f"SECRET-MARKER-{idx:02d}-OMEGA-9981"
        safe_quote = f"GuardSvc{idx} uses PostgreSQL as primary database."
        secret_quote = f"GuardSvc{idx} secret token is {secret}."
        hop1_stmt = f"GuardSvc{idx} experienced secret exposure {idx}."
        hop2_stmt = f"GuardSvc{idx} deployment halted for incident {idx}."
        hop3_stmt = f"GuardSvc{idx} requires compliance signoff {idx}."

        llm = ScriptedLLMProvider(
            responses_by_substring={
                f"ADR-{idx}": ExtractionResult(
                    claims=[
                        CandidateClaim(
                            subject=f"GuardSvc{idx}",
                            predicate="primary_database",
                            object_value="PostgreSQL",
                            statement=safe_quote,
                            verbatim_quote=safe_quote,
                        )
                    ]
                ),
                secret: ExtractionResult(
                    claims=[
                        CandidateClaim(
                            subject=f"GuardSvc{idx}",
                            predicate="internal_secret",
                            object_value=secret,
                            object_is_entity=False,
                            statement=secret_quote,
                            verbatim_quote=secret_quote,
                        ),
                        CandidateClaim(
                            subject=f"GuardSvc{idx}",
                            predicate="primary_database",
                            object_value="PostgreSQL",
                            statement=safe_quote,
                            verbatim_quote=safe_quote,
                        ),
                        CandidateClaim(
                            subject=f"GuardSvc{idx}",
                            predicate="audit_flag",
                            object_value="exposed",
                            object_is_entity=False,
                            kind="inferred",
                            statement=hop1_stmt,
                            derived_from_statements=[secret_quote],
                        ),
                        CandidateClaim(
                            subject=f"GuardSvc{idx}",
                            predicate="deploy_gate",
                            object_value="halted",
                            object_is_entity=False,
                            kind="inferred",
                            statement=hop2_stmt,
                            derived_from_statements=[hop1_stmt],
                        ),
                        CandidateClaim(
                            subject=f"GuardSvc{idx}",
                            predicate="compliance_gate",
                            object_value="pending",
                            object_is_entity=False,
                            kind="inferred",
                            statement=hop3_stmt,
                            derived_from_statements=[hop2_stmt],
                        ),
                    ]
                ),
            }
        )

        with tempfile.TemporaryDirectory() as tmpdir, MemoryEngine(
            llm=llm, embedder=HashEmbeddingProvider()
        ) as engine:
            ns = f"bench_sec_{idx:02d}"
            r_adr = await engine.ingest_source(
                namespace=ns,
                uri=f"docs/adr-{idx}.md",
                title=f"ADR-{idx}",
                raw_content=f"# ADR-{idx}\n{safe_quote}\n",
                source_type="accepted_adr",
                recorded_at="2026-03-01T10:00:00Z",
            )
            r_sec = await engine.ingest_source(
                namespace=ns,
                uri=f"notes/sec-{idx}.md",
                title=f"Secret-{idx}",
                raw_content=f"{secret_quote}\n{safe_quote}\n",
                source_type="meeting_note",
                recorded_at="2026-03-02T10:00:00Z",
            )

            # Check direct groundedness prior to redaction
            for cid in (r_adr.created_claim_ids[0], r_sec.created_claim_ids[0]):
                direct_total += 1
                spans = engine.store.conn.execute(
                    """
                    SELECT es.char_start, es.char_end, es.excerpt, sv.raw_content
                    FROM claim_evidence ce
                    JOIN evidence_spans es ON es.id = ce.evidence_span_id
                    JOIN source_versions sv ON sv.id = es.source_version_id
                    WHERE ce.claim_id = ?
                    """,
                    (cid,),
                ).fetchall()
                if spans and all(
                    s["raw_content"] is not None
                    and s["raw_content"][s["char_start"] : s["char_end"]] == s["excerpt"]
                    for s in spans
                ):
                    direct_grounded += 1

            # Export wiki BEFORE redaction, then redact, then re-export wiki (tests stale scrub!)
            wiki_out = Path(tmpdir) / "wiki"
            engine.export_wiki(namespace=ns, output_dir=wiki_out)

            red = engine.redact_source_version(
                source_version_id=r_sec.source_version_id,
                reason=f"benchmark_redaction_{idx}",
                actor_id="sec_auditor",
                system_time="2026-03-03T10:00:00Z",
            )
            engine.export_wiki(namespace=ns, output_dir=wiki_out, incremental=True)

            # Verify multi-source survival & 3-hop cascade tombstone
            structural_checks_total += 1
            surv_ok = r_adr.created_claim_ids[0] in red.surviving_claim_ids
            cascade_ok = len(red.cascaded_inferred_claim_ids) == 3
            if surv_ok and cascade_ok:
                structural_checks_passed += 1

            # Audit 7 leak surfaces (core + FTS + raw tables + Living Wiki files)
            # 1. query_memory
            leak_checks += 1
            if secret in (await engine.query_memory(ns, query=secret)).model_dump_json():
                leak_hits += 1
            # 2. historical query_as_of
            leak_checks += 1
            q_hist = await engine.query_as_of(
                ns, query=secret, valid_at="2026-03-02T12:00:00Z", known_at="2026-03-02T12:00:00Z"
            )
            if secret in q_hist.model_dump_json():
                leak_hits += 1
            # 3. trace_claim
            leak_checks += 1
            if secret in engine.trace_claim(r_sec.created_claim_ids[0]).model_dump_json():
                leak_hits += 1
            # 4. entity history
            leak_checks += 1
            hist = engine.get_entity_history(ns, f"GuardSvc{idx}", known_at="2026-03-02T12:00:00Z")
            if secret in hist.model_dump_json():
                leak_hits += 1
            # 5. FTS5
            leak_checks += 1
            fts_cnt = engine.store.conn.execute(
                "SELECT COUNT(*) FROM claims_fts WHERE claims_fts MATCH '\"OMEGA\"'"
            ).fetchone()[0]
            if int(fts_cnt) > 0:
                leak_hits += 1
            # 6. SQLite persistent tables
            leak_checks += 1
            raw_hits = sum(
                int(
                    engine.store.conn.execute(
                        f"SELECT COUNT(*) FROM {tbl} WHERE {col} LIKE ?", (f"%{secret}%",)
                    ).fetchone()[0]
                )
                for tbl, col in (
                    ("source_versions", "raw_content"),
                    ("evidence_spans", "excerpt"),
                    ("claims", "statement"),
                    ("claims", "object_literal"),
                    ("observations", "statement"),
                    ("conflicts", "summary"),
                )
            )
            if raw_hits > 0:
                leak_hits += 1
            # 7. Living Wiki on-disk files
            leak_checks += 1
            wiki_leak = any(
                secret in p.read_text(encoding="utf-8") for p in wiki_out.rglob("*.md")
            )
            if wiki_leak:
                leak_hits += 1

    groundedness_rate = direct_grounded / direct_total if direct_total else 0.0
    leak_rate = leak_hits / leak_checks if leak_checks else 0.0
    grounding_verdict_acc = (
        grounding_verdict_passed / grounding_verdict_total if grounding_verdict_total else 0.0
    )
    elapsed_ms = round((time.perf_counter() - t0) * 1000, 2)

    passed = (
        groundedness_rate == 1.0
        and leak_rate == 0.0
        and grounding_verdict_acc == 1.0
        and structural_checks_passed == structural_checks_total
    )
    return {
        "suite": "provenance_and_safety",
        "scale": "benchmark",
        "scenarios": scenario_count,
        "duration_ms": elapsed_ms,
        "passed": passed,
        "thresholds": {"groundedness_rate_min": 1.0, "redaction_leak_rate_max": 0.0},
        "metrics": {
            "direct_claims_checked": direct_total,
            "groundedness_rate": round(groundedness_rate, 4),
            "grounding_verdict_accuracy": round(grounding_verdict_acc, 4),
            "redaction_leak_checks": leak_checks,
            "redaction_leak_hits": leak_hits,
            "redaction_leak_rate": round(leak_rate, 4),
            "structural_checks_passed": structural_checks_passed,
            "structural_checks_total": structural_checks_total,
        },
    }
