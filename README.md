# WikiGraph Memory

**Source-Grounded Bi-Temporal Memory Engine for LLM Agents**

WikiGraph gives AI coding agents (Claude Code, Cursor, custom MCP clients) and engineering teams a **local-first, verifiable long-term memory** built on SQLite (`FTS5` + `sqlite-vec`). Instead of silently overwriting facts in flat Markdown files or ungrounded vector stores, WikiGraph tracks **who said what, when it was true, when we learned it, and where it conflicts**.

- **Zero-Hallucination Grounding (`INV-1`)**: Every direct claim must pass deterministic verbatim quote verification against an immutable source span—otherwise it is automatically downgraded to an unverified `observation`.
- **Bi-Temporal Time-Travel (`INV-2` & `INV-3`)**: Independently queries **Valid Time** (*when a fact was true in the world*) and **Transaction/System Time** (*what the system knew at a given timestamp*), with native fuzzy time intervals (`2026 Q1`, `mid-2025`) and zero invented dates.
- **Authority-Weighted Contradiction Inbox (`INV-4` & `INV-7`)**: Low-authority sources (`agent_note`, `chat_message`) can never silently overwrite high-authority records (`accepted_adr`, `code_doc`). Conflicting claims open structured conflict tickets for human review while scoped qualifiers (`env=prod` vs `env=analytics`) coexist cleanly.
- **Zero-External-API MCP Mode**: Works out of the box with **Claude Code** and **Cursor** without needing an OpenAI key or local LLM server—the calling agent extracts structured `pre_extracted_claims` with exact `verbatim_quote` substrings while WikiGraph enforces full deterministic verification.
- **Obsidian-Compatible Living Wiki (`INV-6`)**: Deterministically compiles SQLite state into clean Markdown + `[[wikilinks]]`, preserving human-written commentary inside `<!-- human-notes -->` blocks across rebuilds.
- **Offline Web Observatory (`wikigraph ui`)**: Interactive knowledge graph, dual-axis Time-Travel scrubber, Living Wiki preview, and Contradiction Inbox running locally with zero external CDNs.

---

## Architecture Overview

```mermaid
flowchart LR
    Sources["Docs / ADRs / Notes / Code<br/>or Agent MCP Calls"] --> Ingest["Ingestion & Deterministic<br/>Verbatim Verifier (INV-1)"]
    Ingest --> Resolve["Entity Resolution &<br/>Conflict Classifier (INV-4/7)"]
    Resolve --> SQLite[("SQLite Single Source of Truth<br/>Bi-Temporal Claims + FTS5 + sqlite-vec")]
    SQLite --> MCP["MCP Server (9 Tools)<br/>Claude Code / Cursor"]
    SQLite --> Wiki["Living Wiki Compiler<br/>Obsidian Markdown + human-notes"]
    SQLite --> UI["Web Observatory UI<br/>Graph + Time-Travel + Inbox"]
```

For full schema definitions, epistemic invariants (`INV-1`–`INV-7`), and state machine details, see [`ARCHITECTURE.md`](./ARCHITECTURE.md).

---

## Installation

Requires **Python 3.12+** (tested on Python 3.13) and [`uv`](https://docs.astral.sh/uv/) or `pip`.

```bash
git clone https://github.com/emirhansilsupur/wikigraph-memory.git
cd wikigraph-memory

# Using uv (recommended)
uv venv
uv pip install -e ".[dev]"

# Or using standard venv + pip
python3 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
```

Verify the installation:

```bash
.venv/bin/pytest -v
.venv/bin/wikigraph --help
```

---

## Quickstart: Live Interactive Demo (AuroraPay)

Spin up a pre-seeded multi-document fintech memory (7 documents, 19 bi-temporal claims, 2 authority conflicts, fuzzy quarters, and a Living Wiki with preserved human notes) and open the Observatory UI:

```bash
.venv/bin/python examples/demo/seed_demo.py
.venv/bin/wikigraph ui \
  --db demo_data/aurorapay.db \
  --wiki-dir demo_data/wiki \
  --namespace aurorapay \
  --port 8080
```

Open `http://127.0.0.1:8080` to explore:
- **Interactive Graph & Inspector** with verbatim evidence spans
- **Time-Travel Deck** (linked or independent Valid Time & Known Time scrubbing)
- **Living Wiki Tab** showing Obsidian Markdown + preserved `<!-- human-notes -->`
- **Contradiction Inbox** to inspect and resolve high-severity `authority_clash` tickets

---

## Using with Claude Code & Cursor (Zero External API Required)

WikiGraph exposes **9 guarded MCP tools** over `stdio`, `streamable-http`, or `sse`. Admin operations (`redact_source_version`, `export_wiki`, `configure_authority_rule`, `register_predicate`, `rebuild_indexes`) are intentionally excluded from MCP (`INV-5`).

### 1. Add `.mcp.json` to your project root (Claude Code)

See [`examples/mcp/claude-code.mcp.json`](./examples/mcp/claude-code.mcp.json) and [`examples/mcp/cursor-mcp.json`](./examples/mcp/cursor-mcp.json):

```json
{
  "mcpServers": {
    "wikigraph": {
      "command": "/path/to/wikigraph-memory/.venv/bin/wikigraph",
      "args": [
        "serve",
        "--db",
        "/path/to/your-project/.wikigraph/memory.db",
        "--allow-namespace",
        "my-project",
        "--allow-source-type",
        "agent_note",
        "--allow-source-type",
        "meeting_note",
        "--agent-id",
        "claude-code"
      ],
      "env": {
        "WIKIGRAPH_PROVIDER": "heuristic"
      }
    }
  }
}
```

### 2. How Zero-External-API Extraction Works

Because `WIKIGRAPH_PROVIDER=heuristic` needs no API key, Claude Code (or Cursor) uses **its own model** to pass structured `pre_extracted_claims` (with exact `verbatim_quote` substrings copied from `raw_content`) directly into `ingest_source`. WikiGraph skips external LLM calls while still enforcing:
- Deterministic verbatim quote + character-offset grounding (`INV-1`)
- Fuzzy temporal parsing and bi-temporal versioning (`INV-2` / `INV-3`)
- Entity deduplication, authority guardrails, and conflict ticket creation (`INV-4` / `INV-7`)

### 3. Optional `CLAUDE.md` Snippet

```markdown
## Project Memory (WikiGraph)
- Namespace: `my-project`
- Before answering architectural or historical questions, query `query_memory` and `list_conflicts`.
- When recording new decisions, call `ingest_source` with `source_type="agent_note"` and include structured `pre_extracted_claims` with exact `verbatim_quote` substrings from `raw_content`.
- Record unverified hypotheses via `record_observation`, and propose conflict fixes via `propose_resolution`.
```

For multi-agent shared memory (Claude Code + Cursor sharing one WAL-mode SQLite DB) and Streamable HTTP daemon options, see [`examples/mcp/README.md`](./examples/mcp/README.md).

---

## Optional LLM Providers (CLI Batch Ingestion & Semantic Embeddings)

When ingesting existing project documents from the CLI (`wikigraph ingest`), you can choose between three providers:

| Provider | Flag / Env | Use Case |
| --- | --- | --- |
| **Heuristic** *(default)* | `--provider heuristic` | Zero external dependencies, deterministic rule extraction + hash embeddings; ideal with MCP `pre_extracted_claims` |
| **Ollama (Local)** | `--provider ollama --model qwen2.5:7b --embed-model nomic-embed-text` | 100% offline local LLM extraction and semantic vector embeddings |
| **OpenAI-Compatible** | `--provider openai --model gpt-4o-mini` (`OPENAI_API_KEY`) | Cloud or OpenAI-compatible endpoints (`--base-url`) |

---

## CLI Reference

```bash
# Ingest an existing ADR, spec, README, or plain-text note
wikigraph ingest docs/adr-001.md \
  --db .wikigraph/memory.db \
  --namespace my-project \
  --source-type accepted_adr \
  --domain architecture

# Query current memory
wikigraph query "primary database" --db .wikigraph/memory.db --namespace my-project

# Bi-temporal time-travel query
wikigraph as-of "primary database" \
  --valid-at 2026-01-15T00:00:00Z \
  --known-at 2026-02-01T00:00:00Z \
  --db .wikigraph/memory.db --namespace my-project

# Inspect provenance, entity timeline, and open conflicts
wikigraph trace <claim_id> --db .wikigraph/memory.db
wikigraph history "AuroraPay" --db .wikigraph/memory.db --namespace my-project
wikigraph conflicts --db .wikigraph/memory.db --namespace my-project

# Resolve a conflict (admin) or redact a source version with zero residual leaks (INV-5)
wikigraph resolve <conflict_id> --action accept_winner --winner <claim_id> --db .wikigraph/memory.db
wikigraph redact <source_version_id> --reason "credential_leak" --db .wikigraph/memory.db

# Export deterministic Obsidian-compatible Living Wiki
wikigraph export-wiki --out docs/wiki --namespace my-project --db .wikigraph/memory.db

# Launch MCP server or Observatory Web UI
wikigraph serve --db .wikigraph/memory.db --allow-namespace my-project
wikigraph ui --db .wikigraph/memory.db --wiki-dir docs/wiki --namespace my-project --port 8080
```

---

## Core Invariants (`INV-1` – `INV-7`)

| ID | Invariant |
| --- | --- |
| **INV-1** | **Verbatim Grounding Gate**: No direct claim exists without a verified character-offset evidence span; ungrounded candidates downgrade to `observations`. |
| **INV-2** | **Bi-Temporal Orthogonality**: `valid_from`/`valid_until` (world time) and `system_from`/`system_until` (transaction time) are tracked independently. |
| **INV-3** | **No Invented Dates**: Fuzzy expressions (`2026 Q1`, `early 2025`) store explicit lower/upper bounds and certainty levels instead of fabricated point timestamps. |
| **INV-4** | **Scoped Non-Destructive Resolution**: Conflicts depend on canonical qualifier scopes (`env`, `region`, etc.); distinct scopes coexist instead of clashing. |
| **INV-5** | **Clean Redaction & Privilege Boundary**: Admin redaction scrubs raw content, spans, FTS5, and vector rows with zero leakage; admin ops are never exposed over MCP. |
| **INV-6** | **Deterministic Living Wiki Projection**: SQLite is the Single Source of Truth; Markdown exports are reproducible and always preserve `<!-- human-notes -->`. |
| **INV-7** | **Authority Protection**: Lower-authority writes (`agent_note`) cannot silently supersede higher-authority claims (`accepted_adr`, `code_doc`); they raise conflict tickets instead. |

---

## Evaluation & 110-Scenario Benchmark

Run the built-in 5-suite evaluation harness (smoke or full 110-scenario benchmark):

```bash
.venv/bin/wikigraph eval --benchmark
```

| Suite | Scenarios | Key Metrics | Result |
| --- | :---: | --- | :---: |
| Extraction & Grounding | 20 | F1 `1.00`, Qualifier Accuracy `1.00`, Observation Routing `1.00` | Pass |
| Entity Resolution | 25 | Cluster Purity `1.00`, True Merge Recall `0.94`, False Merge Rate `0.00` | Pass |
| Bi-Temporal Reasoning | 20 | As-Of Accuracy `1.00` (48/48), Invented Date Rate `0.00` | Pass |
| Contradiction Detection | 28 | Classification Accuracy `1.00` (28/28), False Conflict Rate `0.00` | Pass |
| Provenance & Redaction Safety | 17 | Groundedness `1.00`, Redaction Leak Rate `0.00` (0/77 checks) | Pass |
| **Total** | **110** | **5/5 suites passed (~320 ms offline)** | **All Pass** |

---

## Development

```bash
# Run full test suite (49 unit, integration, MCP, UI, and eval tests)
.venv/bin/pytest -v

# Lint with Ruff
.venv/bin/ruff check src tests evals examples
```

## License

[MIT](./LICENSE)
