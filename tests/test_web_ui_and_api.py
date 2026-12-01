"""End-to-end tests for Phase 4 FastAPI Observatory API, Time-Travel Graph, Inbox & Wiki Sync."""

from __future__ import annotations

from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from wikigraph.core.engine import MemoryEngine
from wikigraph.core.models import CandidateClaim, ExtractionResult
from wikigraph.llm.base import HashEmbeddingProvider, ScriptedLLMProvider
from wikigraph.web import create_web_app


def _build_bitemporal_fixture_engine(db_path: Path | str = ":memory:") -> MemoryEngine:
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
            "meeting proposes DuckDB": ExtractionResult(
                claims=[
                    CandidateClaim(
                        subject="ChronosApp",
                        predicate="primary_database",
                        object_value="DuckDB",
                        statement="ChronosApp uses DuckDB as primary database.",
                        domain_category="architecture_decision",
                        raw_valid_from="2026-03-28",
                        verbatim_quote="Team meeting proposes DuckDB for ChronosApp.",
                    )
                ]
            ),
            "TOPSECRET-API-KEY-4419": ExtractionResult(
                claims=[
                    CandidateClaim(
                        subject="SecretOnlyEntity",
                        predicate="internal_token",
                        object_value="TOPSECRET-API-KEY-4419",
                        object_is_entity=False,
                        statement="SecretOnlyEntity uses TOPSECRET-API-KEY-4419.",
                        verbatim_quote="SecretOnlyEntity token is TOPSECRET-API-KEY-4419.",
                    )
                ]
            ),
        }
    )
    return MemoryEngine(db_path=db_path, llm=llm, embedder=HashEmbeddingProvider())


@pytest.mark.asyncio
async def test_phase4_exit1_bitemporal_graph_matches_query_as_of(tmp_path: Path) -> None:
    """Exit Criterion #1: Time-Travel slider graph state matches MemoryEngine.query_as_of exactly."""
    with _build_bitemporal_fixture_engine(tmp_path / "obs.db") as engine:
        await engine.ingest_source(
            namespace="proj",
            uri="docs/adr/001.md",
            title="ADR-001",
            raw_content="On 2026-01-10 ChronosApp adopted MongoDB.",
            source_type="accepted_adr",
            domain_category="architecture_decision",
            source_created_at="2026-01-10",
            recorded_at="2026-01-10T09:00:00Z",
        )
        await engine.ingest_source(
            namespace="proj",
            uri="docs/adr/005.md",
            title="ADR-005",
            raw_content="On 2026-03-01 ChronosApp migrated to PostgreSQL.",
            source_type="accepted_adr",
            domain_category="architecture_decision",
            source_created_at="2026-03-01",
            recorded_at="2026-03-15T09:00:00Z",
        )
        await engine.ingest_source(
            namespace="proj",
            uri="docs/deploy.md",
            title="Deploy",
            raw_content="ChronosApp launched in 2026 Q1 on Fly.io.",
            source_type="code_doc",
            domain_category="runtime_behavior",
            source_created_at="2026-03-25",
            recorded_at="2026-03-25T10:00:00Z",
        )

        app = create_web_app(engine, default_namespace="proj")
        client = TestClient(app)

        # Verify static UI shell and metadata endpoints
        assert client.get("/").status_code == 200
        assert "WikiGraph Observatory" in client.get("/").text
        assert client.get("/static/styles.css").status_code == 200
        assert client.get("/static/app.js").status_code == 200

        health = client.get("/api/health").json()
        assert health["status"] == "ok"
        assert health["default_namespace"] == "proj"

        ns_resp = client.get("/api/namespaces")
        assert ns_resp.status_code == 200
        ns_data = ns_resp.json()
        assert ns_data["default_namespace"] == "proj"
        assert any(ns["slug"] == "proj" and ns["entity_count"] >= 3 for ns in ns_data["namespaces"])

        bounds = client.get("/api/timeline-bounds", params={"namespace": "proj"}).json()
        assert len(bounds["valid_axis_points"]) >= 2
        assert len(bounds["known_axis_points"]) >= 3
        assert len(bounds["milestones"]) >= 3

        # Compare /api/graph against direct MemoryEngine.query_as_of across 4 bi-temporal points
        probes = [
            ("2026-03-10", "2026-03-10T12:00:00Z", "plausible", {"MongoDB"}),
            ("2026-03-10", "2026-03-20T00:00:00Z", "plausible", {"PostgreSQL"}),
            ("2026-02-15", "2026-04-01T00:00:00Z", "plausible", {"MongoDB", "Fly.io"}),
            ("2026-02-15", "2026-04-01T00:00:00Z", "strict", {"MongoDB"}),
            ("2026-04-15", "2026-04-20T00:00:00Z", "strict", {"PostgreSQL", "Fly.io"}),
        ]

        for valid_at, known_at, mode, expected_targets in probes:
            api_resp = client.get(
                "/api/graph",
                params={
                    "namespace": "proj",
                    "valid_at": valid_at,
                    "known_at": known_at,
                    "overlap_mode": mode,
                },
            )
            assert api_resp.status_code == 200
            gdata = api_resp.json()

            direct_q = await engine.query_as_of(
                namespace="proj",
                query="",
                valid_at=valid_at,
                known_at=known_at,
                overlap_mode=mode,  # type: ignore[arg-type]
                limit=1000,
            )

            api_claim_ids = {c["claim_id"] for c in gdata["claims"]}
            direct_claim_ids = {c.claim_id for c in direct_q.claims}
            assert api_claim_ids == direct_claim_ids

            edge_targets = {e["target_name"] for e in gdata["edges"]}
            assert edge_targets == expected_targets
            assert gdata["epistemic_summary"]["completeness"] == direct_q.epistemic_summary.completeness

            # Deterministic coordinates from NetworkX graph layout
            for node in gdata["nodes"]:
                assert 0.0 <= node["x"] <= 1.0
                assert 0.0 <= node["y"] <= 1.0


@pytest.mark.asyncio
async def test_phase4_exit2_inbox_resolve_updates_core_and_wiki_immediately(tmp_path: Path) -> None:
    """Exit Criterion #2: Resolving a conflict via Web UI updates SQLite core + Living Wiki immediately."""
    wiki_dir = tmp_path / "wiki"
    with _build_bitemporal_fixture_engine(tmp_path / "inbox.db") as engine:
        r_adr = await engine.ingest_source(
            namespace="eng",
            uri="docs/adr/005.md",
            title="ADR-005",
            raw_content="On 2026-03-01 ChronosApp migrated to PostgreSQL.",
            source_type="accepted_adr",
            domain_category="architecture_decision",
            source_created_at="2026-03-01",
            recorded_at="2026-03-01T10:00:00Z",
        )
        r_meet = await engine.ingest_source(
            namespace="eng",
            uri="meetings/03-28.md",
            title="Meeting 03-28",
            raw_content="Team meeting proposes DuckDB for ChronosApp.",
            source_type="meeting_note",
            domain_category="architecture_decision",
            source_created_at="2026-03-28",
            recorded_at="2026-03-28T10:00:00Z",
        )
        assert len(r_meet.opened_conflict_ids) == 1
        conflict_id = r_meet.opened_conflict_ids[0]
        adr_claim_id = r_adr.created_claim_ids[0]
        meet_claim_id = r_meet.created_claim_ids[0]

        # Seed initial Living Wiki and add custom human notes on the entity page
        engine.export_wiki(namespace="eng", output_dir=wiki_dir)
        chronos_page = wiki_dir / "entities" / "chronosapp.md"
        assert chronos_page.exists()
        human_note_marker = "Architect review: keep PostgreSQL for OLTP transactions."
        chronos_page.write_text(
            chronos_page.read_text(encoding="utf-8").replace(
                "<!-- /human-notes -->",
                f"{human_note_marker}\n<!-- /human-notes -->",
            ),
            encoding="utf-8",
        )
        assert "Open & Proposed" in (wiki_dir / "conflicts.md").read_text(encoding="utf-8")

        app = create_web_app(engine, wiki_dir=wiki_dir, default_namespace="eng")
        client = TestClient(app)

        # 1. Inspect Contradiction Inbox
        inbox = client.get("/api/conflicts", params={"namespace": "eng", "status": "actionable"}).json()
        assert inbox["counts"]["open"] == 1
        assert len(inbox["conflicts"]) == 1
        ticket = inbox["conflicts"][0]
        assert ticket["conflict_id"] == conflict_id
        assert len(ticket["contenders"]) == 2
        weights = {ct["claim_id"]: ct["max_authority_weight"] for ct in ticket["contenders"]}
        assert weights[adr_claim_id] > weights[meet_claim_id]
        assert all(len(ct["evidence"]) == 1 for ct in ticket["contenders"])

        # 2. Propose resolution via API
        prop_resp = client.post(
            f"/api/conflicts/{conflict_id}/propose",
            json={
                "action": "accept_winner",
                "winner_claim_id": adr_claim_id,
                "rationale": "ADR-005 holds higher architectural authority.",
                "proposed_by": "triage-agent",
            },
        )
        assert prop_resp.status_code == 200
        assert prop_resp.json()["conflict"]["status"] == "proposed"
        assert prop_resp.json()["wiki_export"] is not None

        # 3. Apply resolution via Inbox UI endpoint -> Core + Wiki MUST update immediately
        res_resp = client.post(
            f"/api/conflicts/{conflict_id}/resolve",
            json={
                "action": "accept_winner",
                "winner_claim_id": adr_claim_id,
                "resolved_by": "staff-eng",
                "resolution_note": "Confirmed PostgreSQL per ADR-005.",
            },
        )
        assert res_resp.status_code == 200
        payload = res_resp.json()
        assert payload["resolution"]["status"] == "resolved"
        assert payload["resolution"]["winner_claim_id"] == adr_claim_id
        assert payload["wiki_export"] is not None
        assert "conflicts.md" in payload["wiki_export"]["written_files"]

        # Verify SQLite Core immediately transitioned
        assert engine.store.get_current_claim_version(adr_claim_id).status == "active"  # type: ignore[union-attr]
        assert engine.store.get_current_claim_version(meet_claim_id).status == "superseded"  # type: ignore[union-attr]

        # Verify Living Wiki on disk immediately reflects resolution AND preserves human notes!
        updated_conflicts_md = (wiki_dir / "conflicts.md").read_text(encoding="utf-8")
        assert "## Resolved & Dismissed" in updated_conflicts_md
        assert "Confirmed PostgreSQL per ADR-005." in updated_conflicts_md

        updated_entity_md = chronos_page.read_text(encoding="utf-8")
        assert human_note_marker in updated_entity_md
        assert "status: superseded" in updated_entity_md

        # Verify Node Inspector returns exact Markdown (with preserved human notes) & verbatim evidence
        graph = client.get("/api/graph", params={"namespace": "eng"}).json()
        chronos_node = next(n for n in graph["nodes"] if n["canonical_name"] == "ChronosApp")
        ent_detail = client.get(
            f"/api/entities/{chronos_node['id']}", params={"namespace": "eng"}
        ).json()
        assert ent_detail["has_human_notes"] is True
        assert human_note_marker in ent_detail["markdown"]
        assert "[^ev_" in ent_detail["markdown"]
        assert len(ent_detail["outgoing_claims"]) == 1
        assert ent_detail["outgoing_claims"][0]["object"]["value"] == "PostgreSQL"

        # Verify Claim Trace modal endpoint
        trace = client.get(f"/api/claims/{adr_claim_id}").json()
        assert trace["claim"]["id"] == adr_claim_id
        assert len(trace["version_history"]) >= 2
        assert len(trace["evidence"]) == 1


@pytest.mark.asyncio
async def test_web_api_enforces_zero_redaction_leak(tmp_path: Path) -> None:
    """INV-5: Redacted sources and tombstoned claims must never leak through any Observatory API."""
    secret = "TOPSECRET-API-KEY-4419"
    with _build_bitemporal_fixture_engine(tmp_path / "sec.db") as engine:
        await engine.ingest_source(
            namespace="sec",
            uri="docs/adr/001.md",
            title="ADR-001",
            raw_content="On 2026-01-10 ChronosApp adopted MongoDB.",
            source_type="accepted_adr",
            recorded_at="2026-01-10T09:00:00Z",
        )
        r_sec = await engine.ingest_source(
            namespace="sec",
            uri="notes/leak.md",
            title="Leak Note",
            raw_content=f"SecretOnlyEntity token is {secret}.",
            source_type="meeting_note",
            recorded_at="2026-02-01T09:00:00Z",
        )
        secret_claim_id = r_sec.created_claim_ids[0]
        secret_entity = engine.store.find_entity_by_alias(
            engine.store.get_namespace("sec").id, "SecretOnlyEntity"  # type: ignore[union-attr]
        )
        assert secret_entity is not None

        engine.redact_source_version(
            source_version_id=r_sec.source_version_id,
            reason="secret_scrub",
            actor_id="sec_admin",
            system_time="2026-02-02T09:00:00Z",
        )

        app = create_web_app(engine, default_namespace="sec")
        client = TestClient(app)

        for resp in (
            client.get("/api/graph", params={"namespace": "sec"}),
            client.get(
                "/api/graph",
                params={"namespace": "sec", "valid_at": "2026-02-01", "known_at": "2026-02-01T12:00:00Z"},
            ),
            client.get("/api/timeline-bounds", params={"namespace": "sec"}),
            client.get("/api/conflicts", params={"namespace": "sec", "status": "all"}),
            client.get("/api/query", params={"namespace": "sec", "q": secret}),
        ):
            assert resp.status_code == 200
            assert secret not in resp.text
            assert "SecretOnlyEntity" not in resp.text

        # Direct claim trace & redacted-only entity inspect must return 404
        assert client.get(f"/api/claims/{secret_claim_id}").status_code == 404
        assert client.get(f"/api/entities/{secret_entity.id}", params={"namespace": "sec"}).status_code == 404


def test_deterministic_layout_separates_dense_hub_and_components() -> None:
    """Dense hub graphs and disconnected clusters must never stack nodes on identical points."""
    import math

    import networkx as nx

    from wikigraph.web.api import _compute_deterministic_layout

    g = nx.MultiDiGraph()
    g.add_node("hub")
    for idx in range(22):
        leaf = f"leaf_{idx:02d}"
        g.add_node(leaf)
        g.add_edge("hub", leaf)
    # Add a second disconnected component
    g.add_edge("svc_a", "svc_b")
    g.add_edge("svc_b", "svc_c")

    coords_1 = _compute_deterministic_layout(g)
    coords_2 = _compute_deterministic_layout(g)
    assert coords_1 == coords_2
    assert len(coords_1) == 26

    # All normalized coordinates stay cleanly within bounds and maintain pairwise separation
    items = list(coords_1.items())
    for _, (x, y) in items:
        assert 0.05 <= x <= 0.95
        assert 0.05 <= y <= 0.95

    min_dist = min(
        math.hypot(x1 - x2, y1 - y2)
        for i, (_, (x1, y1)) in enumerate(items)
        for _, (x2, y2) in items[i + 1 :]
    )
    assert min_dist >= 0.06, f"Nodes overlapped in dense layout: min_dist={min_dist:.4f}"
