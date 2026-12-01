"""WikiGraph MCP Server package (Phase 2)."""

from wikigraph.mcp.policy import (
    ADMIN_ONLY_OPERATIONS,
    MCP_EXPOSED_TOOLS,
    MCPAccessPolicy,
    MCPPermissionError,
)
from wikigraph.mcp.server import SERVER_INSTRUCTIONS, create_mcp_server

__all__ = [
    "ADMIN_ONLY_OPERATIONS",
    "MCP_EXPOSED_TOOLS",
    "MCPAccessPolicy",
    "MCPPermissionError",
    "SERVER_INSTRUCTIONS",
    "create_mcp_server",
]
