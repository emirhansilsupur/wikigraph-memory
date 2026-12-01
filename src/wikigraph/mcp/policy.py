"""Permission, namespace isolation, and authority protection policy for WikiGraph MCP server."""

from __future__ import annotations

import hmac
import re
from typing import TYPE_CHECKING

from pydantic import BaseModel, Field

from wikigraph.core.models import ActorType, ConflictStatus, SourceType

if TYPE_CHECKING:
    from wikigraph.core.store import MemoryStore

_NAMESPACE_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._:/-]{0,127}$")

# Operations explicitly excluded from the MCP surface (ARCHITECTURE.md Section 8.1 & INV-5)
ADMIN_ONLY_OPERATIONS: frozenset[str] = frozenset(
    {
        "redact_source_version",
        "purge_namespace",
        "configure_authority_rule",
        "register_predicate",
        "rebuild_indexes",
        "export_wiki",
    }
)

# Exact 9 MVP MCP tools defined in ARCHITECTURE.md Section 8.1
MCP_EXPOSED_TOOLS: tuple[str, ...] = (
    "ingest_source",
    "record_observation",
    "query_memory",
    "query_as_of",
    "trace_claim",
    "get_entity_history",
    "list_conflicts",
    "propose_resolution",
    "apply_resolution",
)


class MCPPermissionError(PermissionError):
    """Structured access control error surfaced as an MCP ToolError."""

    def __init__(self, code: str, message: str, hint: str | None = None) -> None:
        super().__init__(message)
        self.code = code
        self.message = message
        self.hint = hint

    def format_for_tool(self) -> str:
        if self.hint:
            return f"[{self.code}] {self.message} Hint: {self.hint}"
        return f"[{self.code}] {self.message}"


class MCPAccessPolicy(BaseModel):
    """Deterministic guardrails enforcing INV-5, INV-7, and Section 7.2 namespace isolation."""

    allowed_namespaces: set[str] | None = Field(
        default=None,
        description="Optional allowlist of namespace slugs. None permits any valid namespace.",
    )
    allow_namespace_creation: bool = Field(
        default=True,
        description="Whether MCP writes may implicitly create new namespaces.",
    )
    allowed_source_types: set[SourceType] | None = Field(
        default=None,
        description=(
            "Optional allowlist of source_types accepted via ingest_source. "
            "Set e.g. {'agent_note'} to stop agents from writing authoritative ADRs."
        ),
    )
    default_agent_id: str = Field(
        default="mcp-agent",
        description="Fallback writer/actor identity when a tool caller omits agent ID.",
    )
    allow_privileged_resolution: bool = Field(
        default=False,
        description=(
            "If False (default), agents cannot invoke apply_resolution unless a valid "
            "resolution_approval_token is supplied (INV-7)."
        ),
    )
    resolution_approval_token: str | None = Field(
        default=None,
        description="Optional secret token representing explicit human/operator approval for apply_resolution.",
    )
    privileged_actor_ids: set[str] | None = Field(
        default=None,
        description="Optional allowlist of actor IDs permitted to call apply_resolution.",
    )
    require_proposal_before_apply: bool = Field(
        default=False,
        description="Require conflict.status == 'proposed' before apply_resolution succeeds.",
    )

    def validate_namespace(
        self,
        namespace: str,
        *,
        for_write: bool = False,
        store: MemoryStore | None = None,
    ) -> str:
        ns = namespace.strip()
        if not ns or not _NAMESPACE_RE.match(ns):
            raise MCPPermissionError(
                code="INVALID_NAMESPACE",
                message=f"Invalid namespace identifier: {namespace!r}.",
                hint="Use an alphanumeric slug such as 'wikigraph' or 'payments-prod'.",
            )
        if self.allowed_namespaces is not None and ns not in self.allowed_namespaces:
            raise MCPPermissionError(
                code="NAMESPACE_DENIED",
                message=f"Access to namespace '{ns}' is denied by server policy.",
                hint="Use an allowed namespace configured on the MCP server.",
            )
        if (
            for_write
            and not self.allow_namespace_creation
            and store is not None
            and store.get_namespace(ns) is None
        ):
            raise MCPPermissionError(
                code="NAMESPACE_CREATION_DENIED",
                message=f"Creating new namespace '{ns}' via MCP is disabled.",
                hint="Create the namespace via CLI/Admin SDK or use an existing namespace.",
            )
        return ns

    def validate_resource_namespace(
        self,
        resource_namespace_id: str,
        store: MemoryStore,
        *,
        expected_namespace: str | None = None,
        resource_label: str = "resource",
    ) -> str:
        ns_obj = store.get_namespace(resource_namespace_id)
        ns_slug = ns_obj.slug if ns_obj is not None else resource_namespace_id
        self.validate_namespace(ns_slug, for_write=False)

        if expected_namespace is not None:
            expected_clean = self.validate_namespace(expected_namespace, for_write=False)
            if ns_slug != expected_clean:
                raise MCPPermissionError(
                    code="NAMESPACE_MISMATCH",
                    message=(
                        f"Requested {resource_label} does not belong to namespace "
                        f"'{expected_clean}'."
                    ),
                )
        return ns_slug

    def validate_source_type(self, source_type: SourceType) -> SourceType:
        if self.allowed_source_types is not None and source_type not in self.allowed_source_types:
            allowed = ", ".join(sorted(self.allowed_source_types))
            raise MCPPermissionError(
                code="SOURCE_TYPE_DENIED",
                message=f"Source type '{source_type}' is not permitted by MCP server policy.",
                hint=f"Permitted source types: {allowed}.",
            )
        return source_type

    def resolve_agent_id(self, actor_id: str | None) -> str:
        if actor_id is not None and actor_id.strip():
            return actor_id.strip()
        return self.default_agent_id

    def authorize_apply_resolution(
        self,
        *,
        actor_id: str,
        approval_token: str | None = None,
        conflict_status: ConflictStatus | None = None,
    ) -> ActorType:
        """Verify privileged authorization for apply_resolution (INV-7)."""
        token_configured = bool(self.resolution_approval_token)

        if not self.allow_privileged_resolution and not token_configured:
            raise MCPPermissionError(
                code="PRIVILEGED_RESOLUTION_DENIED",
                message=(
                    "apply_resolution is restricted to privileged operators or human approval "
                    "(INV-7)."
                ),
                hint="Submit a reasoned proposal via propose_resolution instead.",
            )

        if token_configured:
            expected = self.resolution_approval_token or ""
            if not approval_token or not hmac.compare_digest(approval_token, expected):
                raise MCPPermissionError(
                    code="INVALID_APPROVAL_TOKEN",
                    message="Missing or invalid approval_token for privileged apply_resolution.",
                    hint="Provide the operator-issued approval token or use propose_resolution.",
                )

        if self.privileged_actor_ids is not None and actor_id not in self.privileged_actor_ids:
            raise MCPPermissionError(
                code="ACTOR_NOT_PRIVILEGED",
                message=f"Actor '{actor_id}' is not authorized for apply_resolution.",
                hint="Use propose_resolution to submit a candidate resolution.",
            )

        if (
            self.require_proposal_before_apply
            and conflict_status is not None
            and conflict_status != "proposed"
        ):
            raise MCPPermissionError(
                code="PROPOSAL_REQUIRED",
                message=(
                    "Server policy requires a recorded proposal (status='proposed') "
                    "before apply_resolution can execute."
                ),
                hint="Call propose_resolution first.",
            )

        return "human" if token_configured else "agent"
