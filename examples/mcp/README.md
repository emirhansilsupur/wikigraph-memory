# WikiGraph MCP Client Configuration Examples

WikiGraph exposes 9 source-grounded bi-temporal memory tools over the Model Context Protocol (MCP):

- **Write (Source):** `ingest_source` (defaults to `source_type="agent_note"`, lowest authority)
- **Write (Observation):** `record_observation` (unverified staging layer; never pollutes `claims`)
- **Read:** `query_memory`, `query_as_of`, `trace_claim`, `get_entity_history`, `list_conflicts`
- **Write (Proposal):** `propose_resolution`
- **Privileged:** `apply_resolution` (disabled for agents by default; requires `--approval-token` or `--allow-privileged-resolution`)

Admin-only operations (`redact_source_version`, `configure_authority_rule`, `register_predicate`, `rebuild_indexes`, `export_wiki`) are **never** exposed over MCP and remain CLI/SDK-only (`INV-5`).

## Multi-Agent Shared Memory Setup

Point both Claude Code and Cursor to the **same SQLite database path** (`--db /path/to/project/.wikigraph/memory.db`). SQLite WAL mode (`busy_timeout=5000ms`) allows safe concurrent access across multiple agent processes.

1. **Claude Code:** Copy [`claude-code.mcp.json`](./claude-code.mcp.json) to `.mcp.json` in your repository root and update `/path/to/...`.
2. **Cursor:** Copy [`cursor-mcp.json`](./cursor-mcp.json) to `.cursor/mcp.json` (or global Cursor MCP settings) and update `/path/to/...`.

## Zero-External-API Extraction Mode

Both example configs set `WIKIGRAPH_PROVIDER=heuristic`, requiring **no external OpenAI or Ollama API key**. When calling `ingest_source`, Claude Code or Cursor can pass structured `pre_extracted_claims` (each with a `verbatim_quote` copied verbatim from `raw_content`), plus optional `pre_extracted_entities` and `pre_extracted_observations`. WikiGraph skips external LLM calls while still enforcing full deterministic `INV-1` verbatim verification, `INV-2`/`INV-3` temporal handling, and `INV-4`/`INV-7` conflict/authority guardrails.

## Security & Authority Guardrails

- `--allow-namespace <slug>` (repeatable): Restricts all read, write, trace, and conflict operations to the specified namespace(s).
- `--allow-source-type agent_note`: Prevents agents from impersonating authoritative `accepted_adr` or `code_doc` sources.
- `--approval-token <secret>` (or `WIKIGRAPH_APPROVAL_TOKEN`): Requires an operator-issued token before `apply_resolution` can close a conflict and transition claim versions.
- `--require-proposal`: Requires a conflict to have a recorded `propose_resolution` (`status='proposed'`) before `apply_resolution` can apply it.

## Streamable HTTP Transport (Shared Daemon)

To run one shared local server for multiple HTTP-capable MCP clients:

```bash
wikigraph serve \
  --transport streamable-http \
  --host 127.0.0.1 \
  --port 8000 \
  --db .wikigraph/memory.db \
  --allow-namespace my-project
```
