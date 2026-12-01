<div align="center">

<img src="docs/assets/logo.svg" alt="WikiGraph Memory Logo" width="68" height="68" />

# WikiGraph Memory

**Source-Grounded Bi-Temporal Memory Engine for AI Coding Agents**

Local-first SQLite memory for **Claude Code**, **Cursor**, and **MCP clients** where every claim requires a verbatim source quote, tracks two independent timelines, and protects architectural decisions from silent overwrites.

<p>
  <a href="https://www.python.org/"><img src="https://img.shields.io/badge/Python-3.12%2B-0EA5E9?style=flat-square&logo=python&logoColor=white" alt="Python 3.12+" /></a>
  <a href="#connect-to-claude-code--cursor"><img src="https://img.shields.io/badge/MCP-9%20Guarded%20Tools-10B981?style=flat-square" alt="MCP 9 Tools" /></a>
  <a href="./ARCHITECTURE.md"><img src="https://img.shields.io/badge/Storage-SQLite%20%2B%20FTS5%20%2B%20sqlite--vec-334155?style=flat-square&logo=sqlite&logoColor=white" alt="SQLite + FTS5 + sqlite-vec" /></a>
  <a href="#zero-external-api-extraction-mode"><img src="https://img.shields.io/badge/External%20LLM%20API-Optional-F59E0B?style=flat-square" alt="External LLM API Optional" /></a>
  <a href="#evaluation-benchmark"><img src="https://img.shields.io/badge/Benchmark-110%2F110%20Passing-16A34A?style=flat-square" alt="Benchmark 110/110" /></a>
  <a href="./LICENSE"><img src="https://img.shields.io/badge/License-MIT-64748B?style=flat-square" alt="MIT License" /></a>
</p>

<p>
  <a href="#why-wikigraph">Why WikiGraph?</a> ·
  <a href="#quickstart">Quickstart</a> ·
  <a href="#connect-to-claude-code--cursor">Claude Code &amp; Cursor</a> ·
  <a href="#how-it-works">How It Works</a> ·
  <a href="#three-surfaces-one-source-of-truth">MCP / UI / Living Wiki</a> ·
  <a href="#epistemic-invariants">Invariants</a> ·
  <a href="#evaluation-benchmark">Benchmark</a>
</p>

<br />

<img src="docs/assets/observatory.png" alt="WikiGraph Observatory — Interactive Graph, Verbatim Inspector, Living Wiki, and Bi-Temporal Time-Travel" width="100%" />

<sub><b>WikiGraph Observatory (<code>wikigraph ui</code>)</b> — Collision-free knowledge graph, verbatim provenance inspector, bi-temporal Time-Travel deck, and Contradiction Inbox running 100% offline.</sub>

</div>

---

## Why WikiGraph?

Most AI memory tools behave like an **unsupervised scratchpad** for your coding agent. WikiGraph behaves like an **auditable decision ledger** your agent cannot silently corrupt:

1. **Agents cannot poison memory with hallucinations.** Every fact saved as a claim must include a word-for-word `verbatim_quote` from the source document. If the quote does not exist verbatim in the source, WikiGraph rejects it from live claims and routes it to an unverified `observations` staging queue (`INV-1`).
2. **Agents cannot silently overwrite your architectural decisions.** Sources carry authority weights (`accepted_adr` = `95`, `code_doc` = `85`, `agent_note` = `35`). If an agent writes *"We use DuckDB"* during a chat while your ADR specifies PostgreSQL, WikiGraph blocks the overwrite and opens a ticket in the **Contradiction Inbox** for you to decide (`INV-7`).
3. **Environments and history never get muddled.** Scoped qualifiers keep `env=prod -> PostgreSQL` and `env=analytics -> ClickHouse` side by side without false clashes (`INV-4`), while bi-temporal tracking lets you scrub back to what was true — and what the team knew — at any point in time (`INV-2`, `INV-3`).
4. **Single SQLite file, zero extra API keys, full visual console.** No Docker, no Neo4j server, and no separate OpenAI billing just to run memory for Claude Code or Cursor — yet you still get an offline interactive graph UI, Time-Travel slider, Contradiction Inbox, and Obsidian Living Wiki in one local package.

| Capability | Flat `MEMORY.md` / Vaults | Vector Memory (`Mem0`-style) | Server Graph DBs (`Graphiti`/Neo4j) | **WikiGraph Memory** |
| :--- | :---: | :---: | :---: | :---: |
| **Infrastructure** | Local files | Vector DB / Cloud | Graph DB server + LLM API | **Single SQLite file (WAL)** |
| **Hallucination Guard** | None | None | Prompt-only | **Deterministic verbatim span check (`INV-1`)** |
| **Temporal Model** | Latest edit wins | Timestamp metadata | Bi-temporal | **Bi-temporal + Fuzzy bounds (`2026 Q1`, `INV-3`)** |
| **ADR / Authority Safety** | Agent overwrites text | Overwrites old fact | Auto-expires old edge | **Authority weights + Contradiction Inbox (`INV-7`)** |
| **Scoped Coexistence** | Manual prose | Collides or overwrites | Custom schema | **`env=prod` vs `env=analytics` coexist (`INV-4`)** |
| **Claude Code Cost** | Free | Needs external API key | Needs external API key | **Zero extra API key (`pre_extracted_claims`)** |
| **Human Inspection** | Obsidian / Editor | Cloud dashboard | External graph browser | **Built-in Web Observatory + Obsidian Living Wiki** |

### What This Looks Like in Practice

```text
Jan 10  ADR-001 (weight 95)   -> "AuroraPay uses MongoDB"                   [active]
Feb 15  ADR-004 (weight 95)   -> "AuroraPay migrated to PostgreSQL (prod)"  [supersedes MongoDB; Jan 10 history preserved]
Mar 01  Spec    (weight 75)   -> "AuroraPay uses ClickHouse (analytics)"    [coexists cleanly: env=analytics != env=prod]
Mar 20  Agent   (weight 35)   -> "AuroraPay uses DuckDB in prod"            [BLOCKED from overwriting ADR-004 -> opens Conflict Ticket]
```

Ask *"What database do we use?"* today and your agent sees **PostgreSQL** (`prod`), **ClickHouse** (`analytics`), and an explicit warning about the open **DuckDB** conflict. Scrub the Time-Travel slider back to **Jan 15** and you see **MongoDB**.

---

## Quickstart

### 1. Install

Requires **Python 3.12+** (tested on 3.13).

```bash
git clone https://github.com/emirhansilsupur/wikigraph-memory.git
cd wikigraph-memory

# Recommended (uv)
uv venv
uv pip install -e ".[dev]"

# Or standard venv + pip
python3 -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
```

### 2. Launch the Interactive Demo (30 Seconds)

Seed the **AuroraPay** sample memory (7 documents, 19 bi-temporal claims, fuzzy quarters, 2 open authority conflicts, and an Obsidian Living Wiki with preserved human notes) and open the Web Observatory:

```bash
.venv/bin/python examples/demo/seed_demo.py
.venv/bin/wikigraph ui \
  --db demo_data/aurorapay.db \
  --wiki-dir demo_data/wiki \
  --namespace aurorapay \
  --port 8080
```

Open **`http://127.0.0.1:8080`** in your browser to inspect nodes, scrub Valid & Known timelines, preview Obsidian Markdown, and resolve conflicts.

---

## Connect to Claude Code & Cursor

WikiGraph runs as a standard MCP server (`stdio`, `streamable-http`, or `sse`) and **does not require an OpenAI key or local Ollama server** when used with Claude Code or Cursor.

### Step 1 — Add `.mcp.json` to your project root

Templates are included in [`examples/mcp/claude-code.mcp.json`](./examples/mcp/claude-code.mcp.json) and [`examples/mcp/cursor-mcp.json`](./examples/mcp/cursor-mcp.json):

```json
{
  "mcpServers": {
    "wikigraph": {
      "command": "/ABSOLUTE/PATH/TO/wikigraph-memory/.venv/bin/wikigraph",
      "args": [
        "serve",
        "--db",
        "/ABSOLUTE/PATH/TO/YOUR_PROJECT/.wikigraph/memory.db",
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

> Add `.wikigraph/` to your project's `.gitignore`. Multiple agents (e.g., Claude Code + Cursor) can safely share the same `.wikigraph/memory.db` concurrently via SQLite WAL mode.

### Step 2 — Bootstrap your project's memory on first run

Start `claude` in your project, verify `/mcp` shows `wikigraph` connected, and paste this one-time bootstrap prompt:

```text
Inspect this repository (README, dependency manifests, configs, and any docs/ADRs).
Record the core architectural facts into WikiGraph MCP (namespace="my-project"):
- Primary database, frameworks/runtime, deployment platform, auth mechanism, API protocols, and critical dependencies.
- Call `ingest_source` with `source_type="agent_note"` and pass structured `pre_extracted_claims`, including `subject`, `predicate`, `object_value`, `statement`, and an exact `verbatim_quote` copied character-for-character from `raw_content`.
- Log any unverified assumptions via `record_observation`.
Summarize how many claims and observations were recorded.
```

### Step 3 — Add a 4-line habit to `CLAUDE.md` (Recommended)

```markdown
## Project Memory (WikiGraph)
- Namespace: `my-project`
- Query `query_memory` and `list_conflicts` before answering architectural or historical questions.
- Record new decisions via `ingest_source` (`source_type="agent_note"`) using `pre_extracted_claims` with exact `verbatim_quote` substrings.
- Use `record_observation` for unverified hypotheses and `propose_resolution` for conflict fixes.
```

### Zero-External-API Extraction Mode

Why is no extra API key needed? When `ingest_source` receives `pre_extracted_claims`, **Claude Code or Cursor performs the extraction using its own active session**, while WikiGraph runs its full deterministic verification pipeline locally:
1. Verifies every `verbatim_quote` character-for-character against `raw_content` (`INV-1`) — any hallucinated or paraphrased quote is automatically downgraded to `observations`.
2. Parses exact and fuzzy temporal intervals (`2026 Q1`, `early 2025`) without inventing dates (`INV-3`).
3. Resolves canonical entities, checks qualifier scopes (`INV-4`), and enforces authority guardrails (`INV-7`).

---

## How It Works

```mermaid
flowchart LR
    subgraph Inputs["Write Channels"]
        CLI_In["CLI Batch Ingest<br/>(ADRs, Specs, Docs, Notes)"]
        MCP_In["Agent MCP Calls<br/>(pre_extracted_claims)"]
    end

    subgraph Gate["Deterministic Epistemic Pipeline"]
        V["Verbatim Quote Verifier<br/>(INV-1 Span Check)"]
        ER["Entity & Alias Resolver<br/>(Zero False-Merge Guard)"]
        CC["Scoped Authority &<br/>Conflict Engine (INV-4 / INV-7)"]
    end

    subgraph SoT["Single Source of Truth"]
        DB[("Bi-Temporal SQLite (WAL)<br/>Claims · Versions · Spans<br/>FTS5 + sqlite-vec")]
        OBS[("Observations Staging<br/>(Ungrounded / Hypotheses)")]
    end

    subgraph Surfaces["Read & Review Surfaces"]
        MCP_Out["MCP Server<br/>(9 Guarded Agent Tools)"]
        UI_Out["Web Observatory<br/>(Graph · Time-Travel · Inbox)"]
        Wiki_Out["Obsidian Living Wiki<br/>(Markdown + human-notes)"]
    end

    CLI_In --> V
    MCP_In --> V
    V -- "Verified Span" --> ER --> CC --> DB
    V -- "Missing / Paraphrased Quote" --> OBS
    DB --> MCP_Out
    DB --> UI_Out
    DB --> Wiki_Out
```

Full data model, SQLite DDL, state transitions, and epistemic rules are documented in **[`ARCHITECTURE.md`](./ARCHITECTURE.md)**.

---

## Three Surfaces, One Source of Truth

### 1. Guarded 9-Tool MCP Server (`wikigraph serve`)

Admin-only operations (`redact_source_version`, `export_wiki`, `configure_authority_rule`, `register_predicate`, `rebuild_indexes`) are **never** registered on the MCP server (`INV-5`).

| Tool | Tier | Purpose |
| :--- | :---: | :--- |
| `ingest_source` | `Write` | Version a source document, verify quotes, resolve entities, and classify conflicts |
| `record_observation` | `Staging` | Store unverified agent hypotheses without polluting grounded `claims` |
| `query_memory` | `Read` | Hybrid `FTS5` + vector search over current state with epistemic completeness signals |
| `query_as_of` | `Read` | Bi-temporal time-travel query across `valid_at` × `known_at` (`plausible` or `strict`) |
| `trace_claim` | `Read` | Full provenance chain: verbatim quotes, character/line offsets, version ledger, audit events |
| `get_entity_history` | `Read` | Chronological supersession and state timeline for an entity |
| `list_conflicts` | `Read` | Inspect open, proposed, resolved, or dismissed contradiction tickets |
| `propose_resolution` | `Proposal` | Submit a reasoned conflict resolution proposal for human review |
| `apply_resolution` | `Privileged` | Disabled for agents by default; requires operator `--approval-token` (`hmac.compare_digest`) |

### 2. Offline Web Observatory (`wikigraph ui`)

A zero-CDN, local-first visual console built with FastAPI + vanilla SVG/DOM (`textContent`-only rendering):
- **Collision-Free Knowledge Graph**: Component-aware radial/force layout, pixel-space label de-overlapping, cursor-centered zoom, `Labels: Auto / All / Off`, and 1-hop neighborhood focus on node click.
- **Bi-Temporal Time-Travel Deck**: Scrub **Valid Time** (*world truth*) and **Known Time** (*system ledger*) together or independently, or jump directly to milestone chips.
- **Node Inspector & Trace Modal**: Read verbatim source quotes, character offsets, pending observations, and version history.
- **Contradiction Inbox**: Compare competing claims side-by-side with authority weights and resolve them (`accept_winner`, `coexist_refine`, `retract_all`, `dismiss`) with instant Living Wiki sync.

### 3. Deterministic Obsidian Living Wiki (`wikigraph export-wiki`)

Compiles SQLite memory into a deterministic Markdown vault with `[[wikilinks]]`, footnotes, and incremental hashing:

```text
docs/wiki/
├── index.md                  # Namespace overview, epistemic stats & entity directory
├── conflicts.md              # Actionable & historical contradiction ledger
├── timeline.md               # Chronological bi-temporal event log
├── entities/
│   ├── aurorapay.md          # Grounded claims, quotes, history + preserved human notes
│   ├── checkoutapi.md
│   └── postgresql.md
└── .wikigraph-manifest.json  # Deterministic SHA-256 manifest for incremental sync
```

Anything written inside `<!-- human-notes:start --> ... <!-- human-notes:end -->` is **always preserved** across incremental and `--full` rebuilds (`INV-6`)—even if an entity's generated claims are later archived or redacted.

---

## Epistemic Invariants

| ID | Invariant | Enforcement |
| :---: | :--- | :--- |
| **INV-1** | **Verbatim Grounding Gate** | Direct claims require a verified character-offset span in an immutable `source_version`; ungrounded candidates route to `observations`. |
| **INV-2** | **Bi-Temporal Orthogonality** | `valid_from`/`valid_until` (world time) and `system_from`/`system_until` (transaction time) are stored and queried independently. |
| **INV-3** | **No Invented Dates** | Fuzzy expressions (`2026 Q1`, `mid-2025`) persist as `[start, end]` bounds + precision metadata instead of fabricated timestamps. |
| **INV-4** | **Scoped Coexistence** | Conflicts are evaluated per canonical qualifier scope (`env`, `region`, `service`); distinct scopes coexist without false alarms. |
| **INV-5** | **Zero-Leak Redaction & Privilege Split** | `wikigraph redact` scrubs raw text, spans, FTS5, vector rows, and orphaned claims (`0%` leak rate); admin ops are excluded from MCP. |
| **INV-6** | **Deterministic Wiki Projection** | SQLite is the Single Source of Truth; Living Wiki exports are byte-reproducible and preserve `<!-- human-notes -->`. |
| **INV-7** | **Authority Protection** | Lower-authority sources (`agent_note`) never silently supersede higher-authority sources (`accepted_adr`, `code_doc`). |

---

## Evaluation Benchmark

WikiGraph ships with an offline, deterministic 5-suite evaluation harness covering software-engineering memory failure modes:

```bash
.venv/bin/wikigraph eval --benchmark
```

| Evaluation Suite | Scenarios | Key Metrics | Status |
| :--- | :---: | :--- | :---: |
| **1. Extraction & Grounding** | 20 | F1 `1.00` · Qualifier Accuracy `1.00` · Observation Routing `1.00` | Pass |
| **2. Entity Resolution** | 25 | Cluster Purity `1.00` · True Merge Recall `0.94` · False Merge Rate `0.00` | Pass |
| **3. Bi-Temporal Reasoning** | 20 | As-Of Accuracy `1.00` (`48/48`) · Invented Date Rate `0.00` | Pass |
| **4. Contradiction Detection** | 28 | Classification Accuracy `1.00` (`28/28`) · False Conflict Rate `0.00` | Pass |
| **5. Provenance & Redaction Safety** | 17 | Groundedness `1.00` · Redaction Leak Rate `0.00` (`0/77` checks) | Pass |
| **Total** | **110** | **5 / 5 suites passed in ~320 ms** | **All Pass** |

---

## Reference & Configuration

<details>
<summary><b>CLI Command Reference</b></summary>

<br />

```bash
# Ingest an authoritative ADR, spec, README, or plain-text note
wikigraph ingest docs/adr-001.md \
  --db .wikigraph/memory.db \
  --namespace my-project \
  --source-type accepted_adr \
  --domain architecture

# Query active grounded memory
wikigraph query "primary database" --db .wikigraph/memory.db --namespace my-project

# Bi-temporal time-travel query
wikigraph as-of "primary database" \
  --valid-at 2026-01-15T00:00:00Z \
  --known-at 2026-02-01T00:00:00Z \
  --overlap-mode plausible \
  --db .wikigraph/memory.db --namespace my-project

# Trace claim provenance, inspect entity history, or list conflicts
wikigraph trace <claim_id> --db .wikigraph/memory.db
wikigraph history "AuroraPay" --db .wikigraph/memory.db --namespace my-project
wikigraph conflicts --db .wikigraph/memory.db --namespace my-project --all

# Resolve a conflict (admin) or redact sensitive source versions (INV-5)
wikigraph resolve <conflict_id> --action accept_winner --winner <claim_id> --db .wikigraph/memory.db
wikigraph redact <source_version_id> --reason "credential_leak" --db .wikigraph/memory.db

# Export Obsidian-compatible Living Wiki
wikigraph export-wiki --out .wikigraph/wiki --namespace my-project --db .wikigraph/memory.db

# Start MCP Server (stdio | streamable-http | sse) or Web Observatory
wikigraph serve --db .wikigraph/memory.db --allow-namespace my-project
wikigraph ui --db .wikigraph/memory.db --wiki-dir .wikigraph/wiki --namespace my-project --port 8080

# Run evaluation suites (smoke or 110-scenario --benchmark)
wikigraph eval --benchmark
```

</details>

<details>
<summary><b>LLM &amp; Embedding Providers (Heuristic · Local Ollama · OpenAI-Compatible)</b></summary>

<br />

When batch-ingesting raw documents from the CLI (`wikigraph ingest`), you can choose between three pluggable providers:

| Provider | CLI Flags / Environment | Best For |
| :--- | :--- | :--- |
| **Heuristic** *(default)* | `--provider heuristic` (`WIKIGRAPH_PROVIDER=heuristic`) | Zero external dependencies, deterministic rule extraction + hash embeddings, and zero-API MCP `pre_extracted_claims` |
| **Ollama (Local)** | `--provider ollama --model qwen2.5:7b --embed-model nomic-embed-text` | 100% offline LLM extraction and local semantic vector embeddings (`http://localhost:11434`) |
| **OpenAI-Compatible** | `--provider openai --model gpt-4o-mini` (`OPENAI_API_KEY` / `WIKIGRAPH_API_KEY`) | Cloud extraction & embeddings (OpenAI, OpenRouter, LiteLLM, vLLM via `--base-url`) |

</details>

<details>
<summary><b>Repository Structure</b></summary>

<br />

```text
wikigraph-memory/
├── ARCHITECTURE.md            # v1.0 specification, DDL, state machines & invariants
├── src/wikigraph/
│   ├── core/                  # Bi-temporal SQLite store, FTS5 + sqlite-vec, temporal math, redaction
│   ├── pipeline/              # Chunker, verbatim grounding verifier, entity resolver, conflict engine
│   ├── mcp/                   # 9-tool MCP server & namespace/authority access policies
│   ├── wiki/                  # Deterministic Obsidian Markdown compiler & human-notes parser
│   ├── web/                   # FastAPI Observatory API & zero-CDN interactive graph UI
│   ├── llm/                   # Heuristic, Ollama, and OpenAI-compatible adapters
│   └── cli.py                 # Typer CLI entry point (`wikigraph`)
├── evals/                     # 5-suite evaluation harness & 110-scenario benchmark
├── examples/
│   ├── demo/seed_demo.py      # Deterministic AuroraPay interactive demo seeder
│   └── mcp/                   # Claude Code & Cursor MCP configuration templates
└── tests/                     # 50 unit, invariant, MCP, Wiki, and Observatory UI tests
```

</details>

<details>
<summary><b>Security &amp; Local-First Notes</b></summary>

<br />

- **Localhost Binding by Default**: `wikigraph ui` and HTTP/SSE MCP transports bind strictly to `127.0.0.1` by default and are designed for single-user local workstations. Do not expose `--host 0.0.0.0` on untrusted networks without an authenticating reverse proxy.
- **Defense-in-Depth Rendering**: The Observatory frontend (`app.js`) renders all entity names, statements, and source excerpts strictly via DOM `textContent` (zero `innerHTML`) and loads zero external CDN assets.
- **Constant-Time Token Checks & Privilege Isolation**: Privileged MCP conflict resolution uses `hmac.compare_digest` on operator tokens, while destructive redaction (`INV-5`) is isolated exclusively to local CLI/SDK execution.

</details>

---

## Development

```bash
# Run all 50 unit, invariant, MCP, Wiki, UI, and eval tests
.venv/bin/pytest -v

# Run Ruff linter
.venv/bin/ruff check src tests evals examples
```

## License

Released under the [MIT License](./LICENSE).
