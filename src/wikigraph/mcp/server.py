"""WikiGraph MCP Server exposing the 9 MVP memory tools via official Python MCP SDK (v2)."""

from __future__ import annotations

import asyncio
from typing import Any

from mcp.server.mcpserver import MCPServer
from mcp.server.mcpserver.exceptions import ToolError
from mcp.types import ToolAnnotations

from wikigraph.core.engine import MemoryEngine
from wikigraph.core.models import (
    CandidateClaim,
    CandidateEntity,
    CandidateObservation,
    Conflict,
    ConflictListResponse,
    ConflictStatus,
    DomainCategory,
    EntityHistoryResponse,
    IngestResult,
    Observation,
    OverlapMode,
    QueryResponse,
    ResolutionAction,
    ResolutionProposal,
    ResolutionResult,
    SourceType,
    TraceClaimResponse,
)
from wikigraph.mcp.policy import MCPAccessPolicy, MCPPermissionError

SERVER_INSTRUCTIONS = (
    "WikiGraph is a Source-Grounded Temporal Memory Engine. "
    "Every claim is backed by verifiable source evidence spans and tracked across "
    "Valid Time and Transaction (System) Time. "
    "Always pass an explicit namespace. "
    "Use record_observation for unverified hypotheses, ingest_source with source_type='agent_note' "
    "for agent-authored notes (which will not silently overwrite higher-authority ADRs or code docs), "
    "and propose_resolution to suggest conflict fixes without bypassing human review. "
    "Zero-external-API extraction mode: when calling ingest_source, you may extract structured "
    "pre_extracted_claims (each with an exact verbatim_quote substring copied from raw_content), "
    "plus optional pre_extracted_entities and pre_extracted_observations directly yourself; "
    "WikiGraph will skip external LLM calls while still enforcing deterministic verbatim grounding "
    "(INV-1), fuzzy temporal bounds (INV-3), and conflict/authority rules (INV-4/INV-7). "
    "Built-in predicates include: primary_database, deployment_platform, architecture_style, "
    "owner, target_release_date, auth_mechanism, api_protocol, uses_library, depends_on, "
    "supports_integration, deprecated_by."
)

_READ_ANNOTATIONS = ToolAnnotations(
    readOnlyHint=True,
    destructiveHint=False,
    idempotentHint=True,
    openWorldHint=False,
)

_WRITE_ANNOTATIONS = ToolAnnotations(
    readOnlyHint=False,
    destructiveHint=False,
    idempotentHint=False,
    openWorldHint=False,
)

_PRIVILEGED_WRITE_ANNOTATIONS = ToolAnnotations(
    readOnlyHint=False,
    destructiveHint=True,
    idempotentHint=False,
    openWorldHint=False,
)


def create_mcp_server(
    engine: MemoryEngine,
    policy: MCPAccessPolicy | None = None,
    *,
    name: str = "wikigraph",
    version: str = "0.1.0",
) -> MCPServer:
    """Create a configured WikiGraph MCPServer exposing the 9 MVP tools from Section 8.1.

    Admin-only operations (redact_source_version, configure_authority_rule, register_predicate,
    rebuild_indexes, export_wiki) are intentionally NOT registered (INV-5).
    """
    active_policy = policy if policy is not None else MCPAccessPolicy()
    write_lock = asyncio.Lock()

    server = MCPServer(
        name=name,
        title="WikiGraph Temporal Memory Engine",
        description="Source-grounded bi-temporal knowledge graph and conflict-aware memory for LLM agents.",
        instructions=SERVER_INSTRUCTIONS,
        version=version,
    )

    # ------------------------------------------------------------------
    # 1. ingest_source (Write - Source)
    # ------------------------------------------------------------------
    @server.tool(
        name="ingest_source",
        title="Ingest Source Document",
        annotations=_WRITE_ANNOTATIONS,
        structured_output=True,
    )
    async def ingest_source(
        namespace: str,
        uri: str,
        title: str,
        raw_content: str,
        source_type: SourceType = "agent_note",
        domain_category: DomainCategory = "general",
        source_created_at: str | None = None,
        writer_agent_id: str | None = None,
        metadata: dict[str, Any] | None = None,
        pre_extracted_claims: list[CandidateClaim] | None = None,
        pre_extracted_entities: list[CandidateEntity] | None = None,
        pre_extracted_observations: list[CandidateObservation] | None = None,
    ) -> IngestResult:
        """Version a source document, extract grounded claims, resolve entities, and detect conflicts.

        Defaults to source_type='agent_note' (lowest authority) so agent notes cannot silently
        overwrite accepted ADRs or code documentation; contradictions open a conflict ticket instead.

        To run with zero external LLM API keys, pass `pre_extracted_claims` (with exact
        `verbatim_quote` substrings from `raw_content`), plus optional `pre_extracted_entities` and
        `pre_extracted_observations`. WikiGraph skips external LLM extraction while still running
        the deterministic Verbatim Grounding Verifier (INV-1) and all conflict/authority checks.
        """
        try:
            ns = active_policy.validate_namespace(namespace, for_write=True, store=engine.store)
            checked_type = active_policy.validate_source_type(source_type)
            actor = active_policy.resolve_agent_id(writer_agent_id)
            async with write_lock:
                return await engine.ingest_source(
                    namespace=ns,
                    uri=uri,
                    title=title,
                    raw_content=raw_content,
                    source_type=checked_type,
                    domain_category=domain_category,
                    source_created_at=source_created_at,
                    writer_agent_id=actor,
                    metadata=metadata,
                    pre_extracted_claims=pre_extracted_claims,
                    pre_extracted_entities=pre_extracted_entities,
                    pre_extracted_observations=pre_extracted_observations,
                )
        except MCPPermissionError as exc:
            raise ToolError(exc.format_for_tool()) from exc
        except ValueError as exc:
            raise ToolError(f"[INVALID_ARGUMENT] {exc}") from exc

    # ------------------------------------------------------------------
    # 2. record_observation (Write - Observation)
    # ------------------------------------------------------------------
    @server.tool(
        name="record_observation",
        title="Record Unverified Observation",
        annotations=_WRITE_ANNOTATIONS,
        structured_output=True,
    )
    async def record_observation(
        namespace: str,
        subject: str,
        predicate: str,
        object_value: str,
        statement: str,
        qualifiers: dict[str, str] | None = None,
        writer_agent_id: str | None = None,
        confidence: float = 0.5,
    ) -> Observation:
        """Record an unverified hypothesis or discovery in the observations staging layer (INV-1)."""
        try:
            ns = active_policy.validate_namespace(namespace, for_write=True, store=engine.store)
            actor = active_policy.resolve_agent_id(writer_agent_id)
            async with write_lock:
                return engine.record_observation(
                    namespace=ns,
                    subject=subject,
                    predicate=predicate,
                    object_value=object_value,
                    statement=statement,
                    qualifiers=qualifiers,
                    writer_agent_id=actor,
                    confidence=confidence,
                )
        except MCPPermissionError as exc:
            raise ToolError(exc.format_for_tool()) from exc
        except ValueError as exc:
            raise ToolError(f"[INVALID_ARGUMENT] {exc}") from exc

    # ------------------------------------------------------------------
    # 3. query_memory (Read)
    # ------------------------------------------------------------------
    @server.tool(
        name="query_memory",
        title="Query Current Memory",
        annotations=_READ_ANNOTATIONS,
        structured_output=True,
    )
    async def query_memory(
        namespace: str,
        query: str = "",
        subject_entity_id: str | None = None,
        predicate: str | None = None,
        qualifiers: dict[str, str] | None = None,
        include_observations: bool = False,
        limit: int = 20,
    ) -> QueryResponse:
        """Search current memory (valid_at=NOW, known_at=NOW) with grounded evidence and completeness."""
        try:
            ns = active_policy.validate_namespace(namespace, for_write=False)
            return await engine.query_memory(
                namespace=ns,
                query=query,
                subject_entity_id=subject_entity_id,
                predicate=predicate,
                qualifiers=qualifiers,
                include_observations=include_observations,
                limit=max(1, min(limit, 100)),
            )
        except MCPPermissionError as exc:
            raise ToolError(exc.format_for_tool()) from exc
        except ValueError as exc:
            raise ToolError(f"[INVALID_ARGUMENT] {exc}") from exc

    # ------------------------------------------------------------------
    # 4. query_as_of (Read - Bi-Temporal)
    # ------------------------------------------------------------------
    @server.tool(
        name="query_as_of",
        title="Bi-Temporal As-Of Query",
        annotations=_READ_ANNOTATIONS,
        structured_output=True,
    )
    async def query_as_of(
        namespace: str,
        query: str = "",
        valid_at: str | None = None,
        known_at: str | None = None,
        overlap_mode: OverlapMode = "plausible",
        subject_entity_id: str | None = None,
        predicate: str | None = None,
        qualifiers: dict[str, str] | None = None,
        include_observations: bool = False,
        limit: int = 20,
    ) -> QueryResponse:
        """Query memory bi-temporally: what was true at `valid_at` according to what was known at `known_at`."""
        try:
            ns = active_policy.validate_namespace(namespace, for_write=False)
            return await engine.query_as_of(
                namespace=ns,
                query=query,
                valid_at=valid_at,
                known_at=known_at,
                overlap_mode=overlap_mode,
                subject_entity_id=subject_entity_id,
                predicate=predicate,
                qualifiers=qualifiers,
                include_observations=include_observations,
                limit=max(1, min(limit, 100)),
            )
        except MCPPermissionError as exc:
            raise ToolError(exc.format_for_tool()) from exc
        except ValueError as exc:
            raise ToolError(f"[INVALID_ARGUMENT] {exc}") from exc

    # ------------------------------------------------------------------
    # 5. trace_claim (Read - Provenance)
    # ------------------------------------------------------------------
    @server.tool(
        name="trace_claim",
        title="Trace Claim Provenance",
        annotations=_READ_ANNOTATIONS,
        structured_output=True,
    )
    async def trace_claim(
        claim_id: str,
        namespace: str | None = None,
    ) -> TraceClaimResponse:
        """Inspect all source evidence spans, DERIVED_FROM lineage, bi-temporal versions, and audit events."""
        try:
            claim = engine.store.get_claim(claim_id)
            if claim is None:
                raise KeyError(f"Claim not found: {claim_id}")
            active_policy.validate_resource_namespace(
                claim.namespace_id,
                engine.store,
                expected_namespace=namespace,
                resource_label=f"claim '{claim_id}'",
            )
            return engine.trace_claim(claim_id)
        except MCPPermissionError as exc:
            raise ToolError(exc.format_for_tool()) from exc
        except KeyError as exc:
            raise ToolError(f"[NOT_FOUND] {exc.args[0]}") from exc
        except ValueError as exc:
            raise ToolError(f"[INVALID_ARGUMENT] {exc}") from exc

    # ------------------------------------------------------------------
    # 6. get_entity_history (Read - Timeline)
    # ------------------------------------------------------------------
    @server.tool(
        name="get_entity_history",
        title="Get Entity History",
        annotations=_READ_ANNOTATIONS,
        structured_output=True,
    )
    async def get_entity_history(
        namespace: str,
        entity_id_or_name: str,
        known_at: str | None = None,
    ) -> EntityHistoryResponse:
        """Return chronological claim timeline, aliases, supersession chains, and conflicts for an entity."""
        try:
            ns = active_policy.validate_namespace(namespace, for_write=False)
            return engine.get_entity_history(
                namespace=ns,
                entity_id_or_name=entity_id_or_name,
                known_at=known_at,
            )
        except MCPPermissionError as exc:
            raise ToolError(exc.format_for_tool()) from exc
        except KeyError as exc:
            raise ToolError(f"[NOT_FOUND] {exc.args[0]}") from exc
        except ValueError as exc:
            raise ToolError(f"[INVALID_ARGUMENT] {exc}") from exc

    # ------------------------------------------------------------------
    # 7. list_conflicts (Read - Conflicts)
    # ------------------------------------------------------------------
    @server.tool(
        name="list_conflicts",
        title="List Conflicts",
        annotations=_READ_ANNOTATIONS,
        structured_output=True,
    )
    async def list_conflicts(
        namespace: str,
        statuses: list[ConflictStatus] | None = None,
    ) -> ConflictListResponse:
        """List open, proposed, or filtered conflict tickets within a namespace."""
        try:
            ns = active_policy.validate_namespace(namespace, for_write=False)
            status_tuple: tuple[ConflictStatus, ...] = (
                tuple(statuses) if statuses else ("open", "proposed")
            )
            items = engine.list_conflicts(namespace=ns, statuses=status_tuple)
            return ConflictListResponse(namespace=ns, conflicts=items, total=len(items))
        except MCPPermissionError as exc:
            raise ToolError(exc.format_for_tool()) from exc
        except ValueError as exc:
            raise ToolError(f"[INVALID_ARGUMENT] {exc}") from exc

    # ------------------------------------------------------------------
    # 8. propose_resolution (Write - Proposal)
    # ------------------------------------------------------------------
    @server.tool(
        name="propose_resolution",
        title="Propose Conflict Resolution",
        annotations=_WRITE_ANNOTATIONS,
        structured_output=True,
    )
    async def propose_resolution(
        conflict_id: str,
        action: ResolutionAction,
        winner_claim_id: str | None = None,
        rationale: str = "",
        proposed_by: str | None = None,
        namespace: str | None = None,
    ) -> Conflict:
        """Submit a reasoned conflict resolution proposal without mutating primary claim versions (INV-7)."""
        try:
            conflict = engine.store.get_conflict(conflict_id)
            if conflict is None:
                raise KeyError(f"Conflict not found: {conflict_id}")
            active_policy.validate_resource_namespace(
                conflict.namespace_id,
                engine.store,
                expected_namespace=namespace,
                resource_label=f"conflict '{conflict_id}'",
            )
            actor = active_policy.resolve_agent_id(proposed_by)
            proposal = ResolutionProposal(
                action=action,
                winner_claim_id=winner_claim_id,
                rationale=rationale,
                proposed_by=actor,
            )
            async with write_lock:
                return engine.propose_resolution(conflict_id=conflict_id, proposal=proposal)
        except MCPPermissionError as exc:
            raise ToolError(exc.format_for_tool()) from exc
        except KeyError as exc:
            raise ToolError(f"[NOT_FOUND] {exc.args[0]}") from exc
        except ValueError as exc:
            raise ToolError(f"[INVALID_ARGUMENT] {exc}") from exc

    # ------------------------------------------------------------------
    # 9. apply_resolution (Privileged)
    # ------------------------------------------------------------------
    @server.tool(
        name="apply_resolution",
        title="Apply Conflict Resolution (Privileged)",
        annotations=_PRIVILEGED_WRITE_ANNOTATIONS,
        structured_output=True,
    )
    async def apply_resolution(
        conflict_id: str,
        action: ResolutionAction,
        winner_claim_id: str | None = None,
        resolved_by: str | None = None,
        resolution_note: str = "",
        approval_token: str | None = None,
        namespace: str | None = None,
    ) -> ResolutionResult:
        """Apply an approved conflict resolution and transition affected claim versions (requires privilege/approval)."""
        try:
            actor = active_policy.resolve_agent_id(resolved_by)
            # Fail-closed: verify privilege/token before checking conflict existence or namespace
            actor_type = active_policy.authorize_apply_resolution(
                actor_id=actor,
                approval_token=approval_token,
                conflict_status=None,
            )
            conflict = engine.store.get_conflict(conflict_id)
            if conflict is None:
                raise KeyError(f"Conflict not found: {conflict_id}")
            active_policy.validate_resource_namespace(
                conflict.namespace_id,
                engine.store,
                expected_namespace=namespace,
                resource_label=f"conflict '{conflict_id}'",
            )
            if active_policy.require_proposal_before_apply and conflict.status != "proposed":
                raise MCPPermissionError(
                    code="PROPOSAL_REQUIRED",
                    message=(
                        "Server policy requires a recorded proposal (status='proposed') "
                        "before apply_resolution can execute."
                    ),
                    hint="Call propose_resolution first.",
                )
            async with write_lock:
                return engine.apply_resolution(
                    conflict_id=conflict_id,
                    action=action,
                    winner_claim_id=winner_claim_id,
                    resolved_by=actor,
                    resolution_note=resolution_note,
                    actor_type=actor_type,
                )
        except MCPPermissionError as exc:
            raise ToolError(exc.format_for_tool()) from exc
        except KeyError as exc:
            raise ToolError(f"[NOT_FOUND] {exc.args[0]}") from exc
        except ValueError as exc:
            raise ToolError(f"[INVALID_ARGUMENT] {exc}") from exc

    return server
