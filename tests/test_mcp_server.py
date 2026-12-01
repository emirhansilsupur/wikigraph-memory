"""Phase 2 integration tests: WikiGraph MCP Server, multi-agent safety, policies, and stdio transport."""

from __future__ import annotations

import asyncio
import contextlib
import sys
from collections.abc import AsyncIterator
from pathlib import Path
from typing import Any

from mcp.client.session import ClientSession
from mcp.client.stdio import StdioServerParameters, stdio_client
from mcp.shared.memory import create_client_server_memory_streams

from wikigraph.core.engine import MemoryEngine
from wikigraph.core.models import (
    CandidateClaim,
    CandidateEntity,
    ExtractionResult,
)
from wikigraph.llm.base import HeuristicLLMProvider, ScriptedLLMProvider
from wikigraph.mcp import (
    ADMIN_ONLY_OPERATIONS,
    MCP_EXPOSED_TOOLS,
    MCPAccessPolicy,
    create_mcp_server,
)


@contextlib.asynccontextmanager
async def open_mcp_client(server: Any) -> AsyncIterator[ClientSession]:
    """Connect an in-memory MCP ClientSession to a WikiGraph MCPServer over JSON-RPC streams."""
    async with create_client_server_memory_streams() as (client_streams, server_streams):
        lowlevel = server._lowlevel_server

        async def _run_server() -> None:
            await lowlevel.run(
                server_streams[0],
                server_streams[1],
                lowlevel.create_initialization_options(),
            )

        task = asyncio.create_task(_run_server())
        try:
            async with ClientSession(client_streams[0], client_streams[1]) as session:
                await session.initialize()
                yield session
        finally:
            task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await task


def _error_text(result: Any) -> str:
    return " ".join(getattr(block, "text", "") for block in result.content)


# ---------------------------------------------------------------------------
# 1. Surface & Registration Tests (INV-5)
# ---------------------------------------------------------------------------


async def test_mcp_tool_surface_and_admin_exclusion() -> None:
    """Server exposes exact 9 MVP tools and never registers admin-only operations (INV-5)."""
    with MemoryEngine(":memory:") as engine:
        server = create_mcp_server(engine)
        async with open_mcp_client(server) as client:
            listed = await client.list_tools()
            names = [tool.name for tool in listed.tools]
            assert set(names) == set(MCP_EXPOSED_TOOLS)
            assert len(names) == 9
            assert set(names).isdisjoint(ADMIN_ONLY_OPERATIONS)

            by_name = {tool.name: tool for tool in listed.tools}
            for read_tool in (
                "query_memory",
                "query_as_of",
                "trace_claim",
                "get_entity_history",
                "list_conflicts",
            ):
                assert by_name[read_tool].annotations is not None
                assert by_name[read_tool].annotations.read_only_hint is True

            assert by_name["apply_resolution"].annotations is not None
            assert by_name["apply_resolution"].annotations.destructive_hint is True


# ---------------------------------------------------------------------------
# 2. Multi-Agent Shared Memory & Authority Protection (Phase 2 Exit Criterion)
# ---------------------------------------------------------------------------


async def test_multi_agent_shared_namespace_and_adr_authority_protection(tmp_path: Path) -> None:
    """Two independent agents share one SQLite DB; agent notes cannot silently overwrite an ADR."""
    db_path = tmp_path / "shared_memory.db"

    adr_text = "Effective 2026-01-15, Atlas uses PostgreSQL as its primary database."
    agent_note_text = "Effective 2026-03-01, Atlas uses MongoDB as its primary database."

    llm_a = ScriptedLLMProvider(
        responses_by_substring={
            "PostgreSQL": ExtractionResult(
                entities=[
                    CandidateEntity(name="Atlas", entity_type="project"),
                    CandidateEntity(name="PostgreSQL", entity_type="technology"),
                ],
                claims=[
                    CandidateClaim(
                        subject="Atlas",
                        predicate="primary_database",
                        object_value="PostgreSQL",
                        object_is_entity=True,
                        object_entity_type="technology",
                        statement="Atlas uses PostgreSQL as its primary database.",
                        domain_category="architecture_decision",
                        raw_valid_from="2026-01-15",
                        verbatim_quote=adr_text,
                        confidence=0.97,
                    )
                ],
            )
        }
    )
    llm_b = ScriptedLLMProvider(
        responses_by_substring={
            "MongoDB": ExtractionResult(
                entities=[
                    CandidateEntity(name="Atlas", entity_type="project"),
                    CandidateEntity(name="MongoDB", entity_type="technology"),
                ],
                claims=[
                    CandidateClaim(
                        subject="Atlas",
                        predicate="primary_database",
                        object_value="MongoDB",
                        object_is_entity=True,
                        object_entity_type="technology",
                        statement="Atlas uses MongoDB as its primary database.",
                        domain_category="architecture_decision",
                        raw_valid_from="2026-03-01",
                        verbatim_quote=agent_note_text,
                        confidence=0.82,
                    )
                ],
            )
        }
    )

    with (
        MemoryEngine(db_path=db_path, llm=llm_a) as engine_a,
        MemoryEngine(db_path=db_path, llm=llm_b) as engine_b,
    ):
        server_a = create_mcp_server(
            engine_a,
            policy=MCPAccessPolicy(
                allowed_namespaces={"atlas"},
                default_agent_id="claude-code",
            ),
        )
        server_b = create_mcp_server(
            engine_b,
            policy=MCPAccessPolicy(
                allowed_namespaces={"atlas"},
                allowed_source_types={"agent_note", "meeting_note"},
                default_agent_id="cursor-agent",
            ),
        )

        async with open_mcp_client(server_a) as agent_a, open_mcp_client(server_b) as agent_b:
            # Agent A ingests the accepted ADR
            res_adr = await agent_a.call_tool(
                "ingest_source",
                {
                    "namespace": "atlas",
                    "uri": "docs/adr/0001-db.md",
                    "title": "ADR-0001 Primary Database",
                    "raw_content": adr_text,
                    "source_type": "accepted_adr",
                    "domain_category": "architecture_decision",
                    "source_created_at": "2026-01-15T10:00:00Z",
                },
            )
            assert not res_adr.is_error
            adr_data = res_adr.structured_content
            assert adr_data is not None
            assert len(adr_data["created_claim_ids"]) == 1
            adr_claim_id = adr_data["created_claim_ids"][0]

            # Agent B immediately sees Agent A's grounded ADR claim across separate DB connections
            q_b = await agent_b.call_tool(
                "query_as_of",
                {
                    "namespace": "atlas",
                    "query": "Atlas primary database",
                    "valid_at": "2026-02-01T00:00:00Z",
                },
            )
            assert not q_b.is_error
            assert q_b.structured_content is not None
            assert q_b.structured_content["epistemic_summary"]["completeness"] == "sufficient"
            assert q_b.structured_content["claims"][0]["object"]["value"] == "PostgreSQL"

            # Agent B attempts to impersonate an accepted_adr -> blocked by policy
            impersonate = await agent_b.call_tool(
                "ingest_source",
                {
                    "namespace": "atlas",
                    "uri": "docs/adr/9999-fake.md",
                    "title": "Fake ADR",
                    "raw_content": agent_note_text,
                    "source_type": "accepted_adr",
                },
            )
            assert impersonate.is_error
            assert "SOURCE_TYPE_DENIED" in _error_text(impersonate)

            # Agent B submits a contradictory note using default source_type='agent_note'
            res_note = await agent_b.call_tool(
                "ingest_source",
                {
                    "namespace": "atlas",
                    "uri": "notes/cursor-session-42.md",
                    "title": "Agent note on Atlas DB",
                    "raw_content": agent_note_text,
                    "domain_category": "architecture_decision",
                    "source_created_at": "2026-03-01T12:00:00Z",
                },
            )
            assert not res_note.is_error
            note_data = res_note.structured_content
            assert note_data is not None
            # Crucial invariant (INV-7): newer lower-authority agent note MUST NOT supersede ADR
            assert note_data["superseded_claim_ids"] == []
            assert len(note_data["opened_conflict_ids"]) == 1

            # Verify ADR is disputed (not superseded) and conflict is authority_clash
            conflicts_res = await agent_a.call_tool("list_conflicts", {"namespace": "atlas"})
            assert not conflicts_res.is_error
            cdata = conflicts_res.structured_content
            assert cdata is not None
            assert cdata["total"] == 1
            assert cdata["conflicts"][0]["conflict_type"] == "authority_clash"
            assert adr_claim_id in cdata["conflicts"][0]["claim_ids"]

            # Agent B records an unverified observation -> staged without polluting claims
            obs_res = await agent_b.call_tool(
                "record_observation",
                {
                    "namespace": "atlas",
                    "subject": "Atlas",
                    "predicate": "uses_library",
                    "object_value": "sqlx",
                    "statement": "Maybe Atlas is evaluating sqlx for migrations.",
                    "confidence": 0.4,
                },
            )
            assert not obs_res.is_error
            assert obs_res.structured_content is not None
            assert obs_res.structured_content["writer_agent_id"] == "cursor-agent"
            assert obs_res.structured_content["status"] == "pending"

            q_after = await agent_a.call_tool(
                "query_as_of",
                {
                    "namespace": "atlas",
                    "query": "Atlas",
                    "valid_at": "2026-04-01T00:00:00Z",
                    "include_observations": True,
                },
            )
            assert not q_after.is_error
            qa = q_after.structured_content
            assert qa is not None
            assert qa["epistemic_summary"]["completeness"] == "partial"
            assert qa["epistemic_summary"]["signals"]["open_conflict_count"] == 1
            assert qa["epistemic_summary"]["signals"]["disputed_claim_count"] == 2
            assert qa["epistemic_summary"]["signals"]["unpromoted_observation_count"] == 1
            assert len(qa["observations"]) == 1


# ---------------------------------------------------------------------------
# 3. Conflict Resolution Privilege Policy (propose vs apply)
# ---------------------------------------------------------------------------


async def test_resolution_privilege_policy_and_approval_token() -> None:
    """Agents may propose resolutions, but apply_resolution is denied without privilege/token."""
    llm = ScriptedLLMProvider(
        responses_by_substring={
            "PostgreSQL": ExtractionResult(
                claims=[
                    CandidateClaim(
                        subject="BillingSvc",
                        predicate="primary_database",
                        object_value="PostgreSQL",
                        statement="BillingSvc uses PostgreSQL.",
                        domain_category="architecture_decision",
                        raw_valid_from="2026-01-10",
                        verbatim_quote="BillingSvc uses PostgreSQL.",
                    )
                ]
            ),
            "MySQL": ExtractionResult(
                claims=[
                    CandidateClaim(
                        subject="BillingSvc",
                        predicate="primary_database",
                        object_value="MySQL",
                        statement="BillingSvc uses MySQL.",
                        domain_category="architecture_decision",
                        raw_valid_from="2026-02-01",
                        verbatim_quote="BillingSvc uses MySQL.",
                    )
                ]
            ),
        }
    )

    with MemoryEngine(":memory:", llm=llm) as engine:
        r1 = await engine.ingest_source(
            namespace="billing",
            uri="adr/001.md",
            title="ADR-1",
            raw_content="BillingSvc uses PostgreSQL.",
            source_type="accepted_adr",
            domain_category="architecture_decision",
        )
        r2 = await engine.ingest_source(
            namespace="billing",
            uri="notes/agent.md",
            title="Agent Note",
            raw_content="BillingSvc uses MySQL.",
            source_type="agent_note",
            domain_category="architecture_decision",
        )
        winner_id = r1.created_claim_ids[0]
        loser_id = r2.created_claim_ids[0]
        conflict_id = r2.opened_conflict_ids[0]

        # Default policy: apply_resolution is completely disabled for agents
        default_server = create_mcp_server(engine, policy=MCPAccessPolicy(default_agent_id="agent-1"))
        async with open_mcp_client(default_server) as client:
            denied = await client.call_tool(
                "apply_resolution",
                {
                    "conflict_id": conflict_id,
                    "action": "accept_winner",
                    "winner_claim_id": winner_id,
                },
            )
            assert denied.is_error
            assert "PRIVILEGED_RESOLUTION_DENIED" in _error_text(denied)

            # Proposing a resolution works and does not mutate claim statuses
            proposed = await client.call_tool(
                "propose_resolution",
                {
                    "conflict_id": conflict_id,
                    "action": "accept_winner",
                    "winner_claim_id": winner_id,
                    "rationale": "ADR-1 is authoritative over unverified agent note.",
                },
            )
            assert not proposed.is_error
            assert proposed.structured_content is not None
            assert proposed.structured_content["status"] == "proposed"
            assert proposed.structured_content["proposed_by"] == "agent-1"

            traced = await client.call_tool("trace_claim", {"claim_id": winner_id})
            assert traced.structured_content is not None
            assert traced.structured_content["current_version"]["status"] == "disputed"

        # Token-gated policy with require_proposal_before_apply=True
        secret = "human-approved-2026-token"
        gated_server = create_mcp_server(
            engine,
            policy=MCPAccessPolicy(
                resolution_approval_token=secret,
                require_proposal_before_apply=True,
                default_agent_id="operator-ui",
            ),
        )
        async with open_mcp_client(gated_server) as client:
            bad_tok = await client.call_tool(
                "apply_resolution",
                {
                    "conflict_id": conflict_id,
                    "action": "accept_winner",
                    "winner_claim_id": winner_id,
                    "approval_token": "wrong-token",
                },
            )
            assert bad_tok.is_error
            assert "INVALID_APPROVAL_TOKEN" in _error_text(bad_tok)

            applied = await client.call_tool(
                "apply_resolution",
                {
                    "conflict_id": conflict_id,
                    "action": "accept_winner",
                    "winner_claim_id": winner_id,
                    "resolved_by": "tech-lead",
                    "resolution_note": "Confirmed ADR-1 stands.",
                    "approval_token": secret,
                },
            )
            assert not applied.is_error
            adata = applied.structured_content
            assert adata is not None
            assert adata["status"] == "resolved"
            assert adata["winner_claim_id"] == winner_id
            assert loser_id in adata["superseded_claim_ids"]

            # Confirm audit log recorded human approval
            traced_after = await client.call_tool("trace_claim", {"claim_id": winner_id})
            assert traced_after.structured_content is not None
            assert traced_after.structured_content["current_version"]["status"] == "active"
            resolved_events = [
                e for e in traced_after.structured_content["events"] if e["event_type"] == "RESOLVED"
            ]
            assert len(resolved_events) == 1
            assert resolved_events[0]["actor_type"] == "human"
            assert resolved_events[0]["actor_id"] == "tech-lead"


async def test_require_proposal_blocks_unproposed_apply() -> None:
    """When require_proposal_before_apply=True, apply_resolution fails until propose_resolution runs."""
    llm = ScriptedLLMProvider(
        responses_by_substring={
            "Redis": ExtractionResult(
                claims=[
                    CandidateClaim(
                        subject="CacheSvc",
                        predicate="primary_database",
                        object_value="Redis",
                        statement="CacheSvc uses Redis.",
                        raw_valid_from="2026-01-01",
                        verbatim_quote="CacheSvc uses Redis.",
                    )
                ]
            ),
            "Valkey": ExtractionResult(
                claims=[
                    CandidateClaim(
                        subject="CacheSvc",
                        predicate="primary_database",
                        object_value="Valkey",
                        statement="CacheSvc uses Valkey.",
                        raw_valid_from="2026-01-01",
                        verbatim_quote="CacheSvc uses Valkey.",
                    )
                ]
            ),
        }
    )
    with MemoryEngine(":memory:", llm=llm) as engine:
        r1 = await engine.ingest_source(
            namespace="cache",
            uri="doc1.md",
            title="Doc1",
            raw_content="CacheSvc uses Redis.",
            source_type="readme",
        )
        r2 = await engine.ingest_source(
            namespace="cache",
            uri="doc2.md",
            title="Doc2",
            raw_content="CacheSvc uses Valkey.",
            source_type="readme",
        )
        conflict_id = r2.opened_conflict_ids[0]
        server = create_mcp_server(
            engine,
            policy=MCPAccessPolicy(
                allow_privileged_resolution=True,
                require_proposal_before_apply=True,
            ),
        )
        async with open_mcp_client(server) as client:
            blocked = await client.call_tool(
                "apply_resolution",
                {
                    "conflict_id": conflict_id,
                    "action": "accept_winner",
                    "winner_claim_id": r1.created_claim_ids[0],
                },
            )
            assert blocked.is_error
            assert "PROPOSAL_REQUIRED" in _error_text(blocked)


# ---------------------------------------------------------------------------
# 4. Namespace Isolation & Cross-Namespace Leak Prevention (Section 7.2)
# ---------------------------------------------------------------------------


async def test_namespace_isolation_blocks_cross_namespace_reads_and_traces() -> None:
    """Allowlisted MCP server cannot read, write, trace, or propose on forbidden namespaces."""
    llm = ScriptedLLMProvider(
        responses_by_substring={
            "Alpha": ExtractionResult(
                claims=[
                    CandidateClaim(
                        subject="AlphaApp",
                        predicate="primary_database",
                        object_value="SQLite",
                        statement="AlphaApp uses SQLite.",
                        verbatim_quote="AlphaApp uses SQLite.",
                    )
                ]
            ),
            "Oracle": ExtractionResult(
                claims=[
                    CandidateClaim(
                        subject="SecretApp",
                        predicate="primary_database",
                        object_value="Oracle",
                        statement="SecretApp uses Oracle.",
                        verbatim_quote="SecretApp uses Oracle.",
                    )
                ]
            ),
            "CockroachDB": ExtractionResult(
                claims=[
                    CandidateClaim(
                        subject="SecretApp",
                        predicate="primary_database",
                        object_value="CockroachDB",
                        statement="SecretApp uses CockroachDB.",
                        verbatim_quote="SecretApp uses CockroachDB.",
                    )
                ]
            ),
        }
    )

    with MemoryEngine(":memory:", llm=llm) as engine:
        alpha_ing = await engine.ingest_source(
            namespace="alpha",
            uri="alpha.md",
            title="Alpha",
            raw_content="AlphaApp uses SQLite.",
            source_type="accepted_adr",
        )
        beta_ing = await engine.ingest_source(
            namespace="beta",
            uri="beta-1.md",
            title="Beta Secret",
            raw_content="SecretApp uses Oracle.",
            source_type="accepted_adr",
        )
        beta_conf = await engine.ingest_source(
            namespace="beta",
            uri="beta-2.md",
            title="Beta Conflict",
            raw_content="SecretApp uses CockroachDB.",
            source_type="agent_note",
        )
        alpha_claim_id = alpha_ing.created_claim_ids[0]
        beta_claim_id = beta_ing.created_claim_ids[0]
        beta_conflict_id = beta_conf.opened_conflict_ids[0]

        server = create_mcp_server(
            engine,
            policy=MCPAccessPolicy(
                allowed_namespaces={"alpha"},
                allow_namespace_creation=False,
            ),
        )
        async with open_mcp_client(server) as client:
            # Direct query/write/history/conflicts against forbidden namespace 'beta'
            for tool_name, args in (
                ("query_memory", {"namespace": "beta", "query": "SecretApp"}),
                ("query_as_of", {"namespace": "beta", "query": "SecretApp"}),
                ("get_entity_history", {"namespace": "beta", "entity_id_or_name": "SecretApp"}),
                ("list_conflicts", {"namespace": "beta"}),
                (
                    "ingest_source",
                    {
                        "namespace": "beta",
                        "uri": "x.md",
                        "title": "X",
                        "raw_content": "SecretApp uses Oracle.",
                    },
                ),
                (
                    "record_observation",
                    {
                        "namespace": "beta",
                        "subject": "SecretApp",
                        "predicate": "owner",
                        "object_value": "Bob",
                        "statement": "Bob owns SecretApp",
                    },
                ),
            ):
                res = await client.call_tool(tool_name, args)
                assert res.is_error, f"Expected {tool_name} on beta to fail"
                assert "NAMESPACE_DENIED" in _error_text(res)

            # ID-based tools cannot bypass namespace allowlist
            trace_beta = await client.call_tool("trace_claim", {"claim_id": beta_claim_id})
            assert trace_beta.is_error
            assert "NAMESPACE_DENIED" in _error_text(trace_beta)

            propose_beta = await client.call_tool(
                "propose_resolution",
                {"conflict_id": beta_conflict_id, "action": "dismiss", "rationale": "escape"},
            )
            assert propose_beta.is_error
            assert "NAMESPACE_DENIED" in _error_text(propose_beta)

            # Allowed namespace works cleanly
            trace_alpha = await client.call_tool(
                "trace_claim", {"claim_id": alpha_claim_id, "namespace": "alpha"}
            )
            assert not trace_alpha.is_error
            assert trace_alpha.structured_content is not None
            assert trace_alpha.structured_content["claim"]["id"] == alpha_claim_id

        # Cross-namespace mismatch when both namespaces are allowed
        dual_server = create_mcp_server(
            engine,
            policy=MCPAccessPolicy(
                allowed_namespaces={"alpha", "beta"},
                allow_namespace_creation=False,
            ),
        )
        async with open_mcp_client(dual_server) as client:
            mismatch = await client.call_tool(
                "trace_claim", {"claim_id": alpha_claim_id, "namespace": "beta"}
            )
            assert mismatch.is_error
            assert "NAMESPACE_MISMATCH" in _error_text(mismatch)

        # Namespace creation guard
        no_create_server = create_mcp_server(
            engine, policy=MCPAccessPolicy(allow_namespace_creation=False)
        )
        async with open_mcp_client(no_create_server) as client:
            blocked_create = await client.call_tool(
                "record_observation",
                {
                    "namespace": "brand-new-ns",
                    "subject": "X",
                    "predicate": "owner",
                    "object_value": "Alice",
                    "statement": "Alice owns X",
                },
            )
            assert blocked_create.is_error
            assert "NAMESPACE_CREATION_DENIED" in _error_text(blocked_create)


# ---------------------------------------------------------------------------
# 5. End-to-End Bi-Temporal query_as_of, trace_claim & get_entity_history
# ---------------------------------------------------------------------------


async def test_mcp_bitemporal_query_as_of_trace_and_entity_history() -> None:
    """Verify backfill (valid_at vs known_at), supersession chain, trace_claim, and entity history."""
    llm = ScriptedLLMProvider(
        responses_by_substring={
            "MongoDB": ExtractionResult(
                claims=[
                    CandidateClaim(
                        subject="Ledger",
                        predicate="primary_database",
                        object_value="MongoDB",
                        statement="Ledger uses MongoDB as its primary database.",
                        domain_category="architecture_decision",
                        raw_valid_from="2026-01-10",
                        verbatim_quote="Effective 2026-01-10, Ledger uses MongoDB.",
                        confidence=0.95,
                    )
                ]
            ),
            "PostgreSQL": ExtractionResult(
                claims=[
                    CandidateClaim(
                        subject="Ledger",
                        predicate="primary_database",
                        object_value="PostgreSQL",
                        statement="Ledger migrated to PostgreSQL as its primary database.",
                        domain_category="architecture_decision",
                        raw_valid_from="2026-03-01",
                        verbatim_quote="Effective 2026-03-01, Ledger migrated to PostgreSQL.",
                        confidence=0.98,
                    )
                ]
            ),
        }
    )

    with MemoryEngine(":memory:", llm=llm) as engine:
        # ADR-1 recorded on Jan 10
        r1 = await engine.ingest_source(
            namespace="ledger",
            uri="docs/adr/0001-mongo.md",
            title="ADR-0001 MongoDB",
            raw_content="Effective 2026-01-10, Ledger uses MongoDB.",
            source_type="accepted_adr",
            domain_category="architecture_decision",
            source_created_at="2026-01-10T09:00:00Z",
            recorded_at="2026-01-10T09:05:00Z",
        )
        # ADR-2 took effect Mar 1, but was backfilled into the system on Mar 15
        r2 = await engine.ingest_source(
            namespace="ledger",
            uri="docs/adr/0002-postgres.md",
            title="ADR-0002 PostgreSQL",
            raw_content="Effective 2026-03-01, Ledger migrated to PostgreSQL.",
            source_type="accepted_adr",
            domain_category="architecture_decision",
            source_created_at="2026-03-01T10:00:00Z",
            recorded_at="2026-03-15T14:00:00Z",
        )
        old_id = r1.created_claim_ids[0]
        new_id = r2.created_claim_ids[0]
        assert r2.superseded_claim_ids == [old_id]

        server = create_mcp_server(engine)
        async with open_mcp_client(server) as client:
            # 1) What did the system know on Mar 10 about Mar 10? (Before backfill -> MongoDB)
            q_before_backfill = await client.call_tool(
                "query_as_of",
                {
                    "namespace": "ledger",
                    "query": "Ledger primary database",
                    "valid_at": "2026-03-10T00:00:00Z",
                    "known_at": "2026-03-10T00:00:00Z",
                },
            )
            assert not q_before_backfill.is_error
            qb = q_before_backfill.structured_content
            assert qb is not None
            assert [c["object"]["value"] for c in qb["claims"]] == ["MongoDB"]

            # 2) What do we know on Mar 20 about Mar 10? (After backfill -> PostgreSQL)
            q_after_backfill = await client.call_tool(
                "query_as_of",
                {
                    "namespace": "ledger",
                    "query": "Ledger primary database",
                    "valid_at": "2026-03-10T00:00:00Z",
                    "known_at": "2026-03-20T00:00:00Z",
                },
            )
            assert not q_after_backfill.is_error
            qa = q_after_backfill.structured_content
            assert qa is not None
            assert [c["object"]["value"] for c in qa["claims"]] == ["PostgreSQL"]

            # 3) What do we know on Mar 20 about Feb 1? (Historical valid time -> MongoDB)
            q_historical = await client.call_tool(
                "query_as_of",
                {
                    "namespace": "ledger",
                    "query": "Ledger primary database",
                    "valid_at": "2026-02-01T00:00:00Z",
                    "known_at": "2026-03-20T00:00:00Z",
                },
            )
            assert not q_historical.is_error
            qh = q_historical.structured_content
            assert qh is not None
            assert [c["object"]["value"] for c in qh["claims"]] == ["MongoDB"]

            # 4) trace_claim verifies verbatim quote, version history, and SUPERSEDES link
            trace_old = await client.call_tool(
                "trace_claim", {"claim_id": old_id, "namespace": "ledger"}
            )
            assert not trace_old.is_error
            to = trace_old.structured_content
            assert to is not None
            assert to["current_version"]["status"] == "superseded"
            assert len(to["version_history"]) == 2
            assert to["evidence"][0]["excerpt"] == "Effective 2026-01-10, Ledger uses MongoDB."
            assert any(rel["relation_type"] == "SUPERSEDES" for rel in to["relations"])

            # 5) get_entity_history returns full chronological timeline with supersession pointers
            hist = await client.call_tool(
                "get_entity_history",
                {
                    "namespace": "ledger",
                    "entity_id_or_name": "Ledger",
                    "known_at": "2026-03-20T00:00:00Z",
                },
            )
            assert not hist.is_error
            hd = hist.structured_content
            assert hd is not None
            assert len(hd["timeline"]) == 2
            assert hd["timeline"][0]["claim_id"] == old_id
            assert hd["timeline"][0]["superseded_by_claim_id"] == new_id
            assert hd["timeline"][1]["claim_id"] == new_id
            assert hd["timeline"][1]["supersedes_claim_id"] == old_id


# ---------------------------------------------------------------------------
# 6. Concurrent Multi-Agent Writes & Real Subprocess Stdio Transport Smoke Test
# ---------------------------------------------------------------------------


async def test_concurrent_mcp_writes_are_serialized_safely() -> None:
    """Parallel ingest_source & record_observation calls on one server do not corrupt SQLite savepoints."""
    with MemoryEngine(":memory:") as engine:
        server = create_mcp_server(engine)
        async with open_mcp_client(server) as client_1, open_mcp_client(server) as client_2:
            tasks = [
                client_1.call_tool(
                    "ingest_source",
                    {
                        "namespace": "concurrent",
                        "uri": f"notes/a-{i}.md",
                        "title": f"Note A-{i}",
                        "raw_content": f"ServiceA{i} uses FastAPI library.",
                        "writer_agent_id": "agent-a",
                    },
                )
                for i in range(4)
            ] + [
                client_2.call_tool(
                    "record_observation",
                    {
                        "namespace": "concurrent",
                        "subject": f"ServiceB{i}",
                        "predicate": "owner",
                        "object_value": "TeamB",
                        "statement": f"TeamB may own ServiceB{i}.",
                        "writer_agent_id": "agent-b",
                    },
                )
                for i in range(4)
            ]
            results = await asyncio.gather(*tasks)
            assert all(not r.is_error for r in results)


async def test_real_cli_stdio_mcp_server_end_to_end(tmp_path: Path) -> None:
    """Spawn actual `wikigraph serve --transport stdio` subprocess and run MCP tools end-to-end."""
    db_path = tmp_path / "stdio_e2e.db"
    params = StdioServerParameters(
        command=sys.executable,
        args=[
            "-m",
            "wikigraph.cli",
            "serve",
            "--transport",
            "stdio",
            "--db",
            str(db_path),
            "--allow-namespace",
            "demo",
            "--agent-id",
            "stdio-tester",
        ],
    )

    async with (
        stdio_client(params) as (read_stream, write_stream),
        ClientSession(read_stream, write_stream) as session,
    ):
        await session.initialize()

        tools = await session.list_tools()
        assert {t.name for t in tools.tools} == set(MCP_EXPOSED_TOOLS)

        ing = await session.call_tool(
            "ingest_source",
            {
                "namespace": "demo",
                "uri": "docs/adr/0001.md",
                "title": "ADR 0001",
                "raw_content": "WikiGraph uses SQLite as its primary database since 2026-03-12.",
                "source_type": "accepted_adr",
                "domain_category": "architecture_decision",
                "source_created_at": "2026-03-12T10:00:00Z",
            },
        )
        assert not ing.is_error
        ing_data = ing.structured_content
        assert ing_data is not None
        assert len(ing_data["created_claim_ids"]) == 1
        claim_id = ing_data["created_claim_ids"][0]

        q = await session.call_tool(
            "query_memory",
            {"namespace": "demo", "query": "WikiGraph primary database"},
        )
        assert not q.is_error
        assert q.structured_content is not None
        assert len(q.structured_content["claims"]) == 1

        tr = await session.call_tool(
            "trace_claim", {"claim_id": claim_id, "namespace": "demo"}
        )
        assert not tr.is_error
        assert tr.structured_content is not None
        assert tr.structured_content["evidence"][0]["uri"] == "docs/adr/0001.md"

        # Verify forbidden namespace blocked over real stdio process
        denied = await session.call_tool(
            "query_memory", {"namespace": "forbidden-ns", "query": "anything"}
        )
        assert denied.is_error
        assert "NAMESPACE_DENIED" in _error_text(denied)


async def test_mcp_ingest_pre_extracted_claims_zero_external_llm_and_inv1_gate() -> None:
    """Claude/Cursor caller-extracted ingest skips external LLM while enforcing INV-1 & INV-7."""

    class _FailIfExtractCalledLLM(HeuristicLLMProvider):
        model_name = "must-not-be-called"

        async def extract(self, chunk: Any, hints: Any) -> ExtractionResult:
            raise AssertionError("External LLM extract() must NOT be called when pre_extracted_* is given")

    with MemoryEngine(":memory:", llm=_FailIfExtractCalledLLM()) as engine:
        server = create_mcp_server(
            engine,
            policy=MCPAccessPolicy(
                allowed_namespaces={"app"},
                default_agent_id="claude-code",
            ),
        )
        async with open_mcp_client(server) as client:
            # 1. Grounded ADR claim + hallucinated quote claim + explicit observation (zero external LLM)
            res1 = await client.call_tool(
                "ingest_source",
                {
                    "namespace": "app",
                    "uri": "docs/adr/001-db.md",
                    "title": "ADR-001",
                    "raw_content": (
                        "# ADR-001\n\n"
                        "Effective 2026-02-01, PayCore uses PostgreSQL as its primary prod database.\n"
                        "We might evaluate Kafka later in 2026 Q4.\n"
                    ),
                    "source_type": "accepted_adr",
                    "domain_category": "architecture_decision",
                    "source_created_at": "2026-02-01",
                    "pre_extracted_entities": [
                        {
                            "name": "PayCore",
                            "entity_type": "service",
                            "aliases": ["PayCore Service"],
                            "description": "Core payment service",
                        },
                        {"name": "PostgreSQL", "entity_type": "database"},
                    ],
                    "pre_extracted_claims": [
                        {
                            "subject": "PayCore",
                            "predicate": "primary_database",
                            "object_value": "PostgreSQL",
                            "object_entity_type": "database",
                            "qualifiers": {"env": "prod"},
                            "statement": "PayCore uses PostgreSQL as its primary prod database.",
                            "domain_category": "architecture_decision",
                            "raw_valid_from": "2026-02-01",
                            "verbatim_quote": (
                                "Effective 2026-02-01, PayCore uses PostgreSQL as its primary prod database."
                            ),
                        },
                        {
                            "subject": "PayCore",
                            "predicate": "deployment_platform",
                            "object_value": "AWS EKS",
                            "statement": "PayCore runs on AWS EKS.",
                            "verbatim_quote": "This sentence does not exist anywhere in the source text.",
                        },
                    ],
                    "pre_extracted_observations": [
                        {
                            "subject": "PayCore",
                            "predicate": "depends_on",
                            "object_value": "Kafka",
                            "statement": "PayCore might evaluate Kafka in 2026 Q4.",
                            "raw_valid_from": "2026 Q4",
                            "confidence": 0.4,
                        }
                    ],
                },
            )
            assert not res1.is_error
            d1 = res1.structured_content
            assert d1 is not None
            # Only the verbatim-verified claim enters `claims`; hallucinated quote downgraded (INV-1)
            assert len(d1["created_claim_ids"]) == 1
            assert len(d1["grounding_failures"]) == 1
            # 1 explicit observation + 1 downgraded hallucinated claim
            assert len(d1["created_observation_ids"]) == 2
            adr_claim_id = d1["created_claim_ids"][0]

            # Trace provenance confirms exact verbatim excerpt and caller extractor_model attribution
            tr = await client.call_tool("trace_claim", {"claim_id": adr_claim_id, "namespace": "app"})
            assert not tr.is_error
            assert tr.structured_content is not None
            ev = tr.structured_content["evidence"][0]
            assert ev["line_start"] == 3
            assert "PostgreSQL" in ev["excerpt"]
            row = engine.store.conn.execute(
                "SELECT extractor_model FROM claim_evidence WHERE claim_id = ?",
                (adr_claim_id,),
            ).fetchone()
            assert row is not None
            assert row["extractor_model"] == "caller:claude-code"

            # 2. Contradictory agent_note with pre-extracted claim triggers INV-7 conflict (does NOT overwrite ADR)
            res2 = await client.call_tool(
                "ingest_source",
                {
                    "namespace": "app",
                    "uri": "notes/claude-note.md",
                    "title": "Claude Note",
                    "raw_content": "Meeting summary says PayCore uses SQLite in prod.",
                    "source_type": "agent_note",
                    "domain_category": "architecture_decision",
                    "source_created_at": "2026-03-01",
                    "pre_extracted_claims": [
                        {
                            "subject": "PayCore",
                            "predicate": "primary_database",
                            "object_value": "SQLite",
                            "object_entity_type": "database",
                            "qualifiers": {"env": "prod"},
                            "statement": "PayCore uses SQLite in prod.",
                            "domain_category": "architecture_decision",
                            "raw_valid_from": "2026-03-01",
                            "verbatim_quote": "Meeting summary says PayCore uses SQLite in prod.",
                        }
                    ],
                },
            )
            assert not res2.is_error
            d2 = res2.structured_content
            assert d2 is not None
            assert len(d2["opened_conflict_ids"]) == 1
            assert d2["superseded_claim_ids"] == []

            # Confirm conflict ticket is visible via list_conflicts
            cnf = await client.call_tool("list_conflicts", {"namespace": "app"})
            assert not cnf.is_error
            assert cnf.structured_content is not None
            assert cnf.structured_content["total"] == 1
