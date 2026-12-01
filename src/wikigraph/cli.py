"""Admin and developer CLI for WikiGraph (ingest, query, as-of, trace, history, conflicts, redact, eval)."""

from __future__ import annotations

import asyncio
import json
import os
import sys
from pathlib import Path
from typing import Annotated, Literal, cast, get_args

import typer

from wikigraph.core.engine import MemoryEngine
from wikigraph.core.models import (
    DomainCategory,
    OverlapMode,
    ResolutionAction,
    SourceType,
)
from wikigraph.llm.base import HashEmbeddingProvider, HeuristicLLMProvider
from wikigraph.llm.ollama import OllamaEmbeddingProvider, OllamaLLMProvider
from wikigraph.llm.openai_compat import OpenAICompatEmbeddingProvider, OpenAICompatLLMProvider
from wikigraph.mcp import MCPAccessPolicy, create_mcp_server

app = typer.Typer(
    name="wikigraph",
    help="WikiGraph — Source-Grounded Temporal Memory Engine CLI",
    no_args_is_help=True,
)


def _build_engine(
    db: Path,
    provider: str = "heuristic",
    model: str | None = None,
    base_url: str | None = None,
    embed_model: str | None = None,
) -> MemoryEngine:
    if provider == "openai":
        eff_base = base_url or "https://api.openai.com/v1"
        llm = OpenAICompatLLMProvider(model=model or "gpt-4o-mini", base_url=eff_base)
        embedder = OpenAICompatEmbeddingProvider(
            model=embed_model or "text-embedding-3-small",
            base_url=eff_base,
        )
        return MemoryEngine(db_path=db, llm=llm, embedder=embedder)
    if provider == "ollama":
        llm = OllamaLLMProvider(model=model, base_url=base_url)
        embedder = OllamaEmbeddingProvider(model=embed_model, base_url=base_url)
        return MemoryEngine(db_path=db, llm=llm, embedder=embedder)
    return MemoryEngine(
        db_path=db,
        llm=HeuristicLLMProvider(),
        embedder=HashEmbeddingProvider(),
    )


def _emit_json(data: object) -> None:
    typer.echo(json.dumps(data, indent=2, ensure_ascii=False))


@app.command()
def ingest(
    file: Annotated[Path, typer.Argument(help="Path to markdown/text source document")],
    namespace: Annotated[str, typer.Option("--namespace", "-n")] = "default",
    source_type: Annotated[SourceType, typer.Option("--source-type", "-t")] = "readme",
    domain: Annotated[DomainCategory, typer.Option("--domain", "-d")] = "general",
    uri: Annotated[str | None, typer.Option("--uri")] = None,
    title: Annotated[str | None, typer.Option("--title")] = None,
    created_at: Annotated[str | None, typer.Option("--created-at")] = None,
    db: Annotated[Path, typer.Option("--db")] = Path("wikigraph.db"),
    provider: Annotated[
        str, typer.Option("--provider", help="LLM provider (heuristic|openai|ollama)")
    ] = "heuristic",
    model: Annotated[str | None, typer.Option("--model")] = None,
    embed_model: Annotated[str | None, typer.Option("--embed-model")] = None,
    base_url: Annotated[str | None, typer.Option("--base-url")] = None,
) -> None:
    """Ingest a document into WikiGraph with verbatim provenance verification."""
    raw = file.read_text(encoding="utf-8")
    with _build_engine(
        db=db,
        provider=provider,
        model=model,
        base_url=base_url,
        embed_model=embed_model,
    ) as engine:
        result = asyncio.run(
            engine.ingest_source(
                namespace=namespace,
                uri=uri or str(file),
                title=title or file.stem,
                raw_content=raw,
                source_type=source_type,
                domain_category=domain,
                source_created_at=created_at,
            )
        )
    _emit_json(result.model_dump())


@app.command()
def query(
    text: Annotated[str, typer.Argument(help="Search query")] = "",
    namespace: Annotated[str, typer.Option("--namespace", "-n")] = "default",
    include_observations: Annotated[bool, typer.Option("--include-observations")] = False,
    limit: Annotated[int, typer.Option("--limit")] = 20,
    db: Annotated[Path, typer.Option("--db")] = Path("wikigraph.db"),
) -> None:
    """Query current memory state with structured epistemic completeness."""
    with _build_engine(db=db) as engine:
        res = asyncio.run(
            engine.query_memory(
                namespace=namespace,
                query=text,
                include_observations=include_observations,
                limit=limit,
            )
        )
    _emit_json(res.model_dump())


@app.command("as-of")
def as_of(
    text: Annotated[str, typer.Argument(help="Search query")] = "",
    namespace: Annotated[str, typer.Option("--namespace", "-n")] = "default",
    valid_at: Annotated[str | None, typer.Option("--valid-at")] = None,
    known_at: Annotated[str | None, typer.Option("--known-at")] = None,
    overlap_mode: Annotated[OverlapMode, typer.Option("--overlap-mode")] = "plausible",
    include_observations: Annotated[bool, typer.Option("--include-observations")] = False,
    limit: Annotated[int, typer.Option("--limit")] = 20,
    db: Annotated[Path, typer.Option("--db")] = Path("wikigraph.db"),
) -> None:
    """Run a bi-temporal query at specific (valid_at, known_at) timestamps."""
    with _build_engine(db=db) as engine:
        res = asyncio.run(
            engine.query_as_of(
                namespace=namespace,
                query=text,
                valid_at=valid_at,
                known_at=known_at,
                overlap_mode=overlap_mode,
                include_observations=include_observations,
                limit=limit,
            )
        )
    _emit_json(res.model_dump())


@app.command()
def trace(
    claim_id: Annotated[str, typer.Argument(help="Claim ID to trace")],
    db: Annotated[Path, typer.Option("--db")] = Path("wikigraph.db"),
) -> None:
    """Inspect full provenance, version history, and audit events for a claim."""
    with _build_engine(db=db) as engine:
        res = engine.trace_claim(claim_id)
    _emit_json(res.model_dump())


@app.command()
def history(
    entity: Annotated[str, typer.Argument(help="Entity ID or name")],
    namespace: Annotated[str, typer.Option("--namespace", "-n")] = "default",
    known_at: Annotated[str | None, typer.Option("--known-at")] = None,
    db: Annotated[Path, typer.Option("--db")] = Path("wikigraph.db"),
) -> None:
    """Display chronological claim history and supersession chain for an entity."""
    with _build_engine(db=db) as engine:
        res = engine.get_entity_history(namespace=namespace, entity_id_or_name=entity, known_at=known_at)
    _emit_json(res.model_dump())


@app.command()
def conflicts(
    namespace: Annotated[str, typer.Option("--namespace", "-n")] = "default",
    all_statuses: Annotated[bool, typer.Option("--all")] = False,
    db: Annotated[Path, typer.Option("--db")] = Path("wikigraph.db"),
) -> None:
    """List open/proposed conflicts (or all conflict tickets with --all)."""
    statuses = ("open", "proposed", "resolved", "dismissed") if all_statuses else ("open", "proposed")
    with _build_engine(db=db) as engine:
        items = engine.list_conflicts(namespace=namespace, statuses=statuses)
    _emit_json([c.model_dump() for c in items])


@app.command()
def resolve(
    conflict_id: Annotated[str, typer.Argument(help="Conflict ID to resolve")],
    action: Annotated[ResolutionAction, typer.Option("--action", "-a")] = "accept_winner",
    winner: Annotated[str | None, typer.Option("--winner", "-w")] = None,
    note: Annotated[str, typer.Option("--note")] = "",
    resolved_by: Annotated[str, typer.Option("--by")] = "admin",
    db: Annotated[Path, typer.Option("--db")] = Path("wikigraph.db"),
) -> None:
    """Apply an approved conflict resolution (privileged admin operation)."""
    with _build_engine(db=db) as engine:
        res = engine.apply_resolution(
            conflict_id=conflict_id,
            action=action,
            winner_claim_id=winner,
            resolved_by=resolved_by,
            resolution_note=note,
            actor_type="human",
        )
    _emit_json(res.model_dump())


@app.command()
def redact(
    source_version_id: Annotated[str, typer.Argument(help="SourceVersion ID to redact")],
    reason: Annotated[str, typer.Option("--reason", "-r")] = "policy_redaction",
    actor: Annotated[str, typer.Option("--by")] = "admin",
    db: Annotated[Path, typer.Option("--db")] = Path("wikigraph.db"),
) -> None:
    """Admin-only redaction: scrub raw source & spans and tombstone orphaned claims (INV-5)."""
    with _build_engine(db=db) as engine:
        res = engine.redact_source_version(
            source_version_id=source_version_id,
            reason=reason,
            actor_id=actor,
        )
    _emit_json(res.model_dump())


@app.command("export-wiki")
def export_wiki_cmd(
    out: Annotated[Path, typer.Option("--out", "-o", help="Target directory for Living Wiki")],
    namespace: Annotated[str, typer.Option("--namespace", "-n")] = "default",
    full: Annotated[
        bool,
        typer.Option("--full", help="Force full rewrite of all pages (preserves human notes)"),
    ] = False,
    known_at: Annotated[
        str | None,
        typer.Option("--known-at", help="Optional ISO timestamp for bi-temporal wiki snapshot"),
    ] = None,
    db: Annotated[Path, typer.Option("--db")] = Path("wikigraph.db"),
) -> None:
    """Admin-only: compile deterministic Obsidian-compatible Living Wiki from SQLite SoT (INV-6)."""
    with _build_engine(db=db) as engine:
        res = engine.export_wiki(
            namespace=namespace,
            output_dir=out,
            incremental=not full,
            known_at=known_at,
        )
    _emit_json(res.model_dump())


@app.command("eval")
def run_eval(
    suite: Annotated[str, typer.Option("--suite", "-s")] = "all",
    benchmark: Annotated[
        bool,
        typer.Option("--benchmark", "-b", help="Run the expanded 110-scenario Phase 4 benchmark"),
    ] = False,
) -> None:
    """Run the 5-suite Evaluation Harness (smoke or 110-scenario --benchmark) and print scorecard."""
    cwd = str(Path.cwd())
    if cwd not in sys.path:
        sys.path.insert(0, cwd)
    repo_root = str(Path(__file__).resolve().parents[2])
    if repo_root not in sys.path:
        sys.path.insert(0, repo_root)

    from evals.runner import run_all_suites

    scale = "benchmark" if benchmark else "smoke"
    report = asyncio.run(run_all_suites(selected_suite=suite, scale=scale))
    _emit_json(report)
    if not report["all_passed"]:
        raise typer.Exit(code=1)


@app.command()
def serve(
    transport: Annotated[
        Literal["stdio", "streamable-http", "sse"],
        typer.Option("--transport", "-t", help="MCP transport protocol"),
    ] = "stdio",
    host: Annotated[str, typer.Option("--host", help="Bind host for HTTP/SSE transports")] = "127.0.0.1",
    port: Annotated[int, typer.Option("--port", help="Bind port for HTTP/SSE transports")] = 8000,
    db: Annotated[
        Path,
        typer.Option("--db", envvar="WIKIGRAPH_DB", help="SQLite memory database path"),
    ] = Path("wikigraph.db"),
    provider: Annotated[
        str,
        typer.Option(
            "--provider",
            envvar="WIKIGRAPH_PROVIDER",
            help="LLM provider (heuristic|openai|ollama)",
        ),
    ] = "heuristic",
    model: Annotated[
        str | None,
        typer.Option("--model", envvar="WIKIGRAPH_MODEL", help="LLM model name"),
    ] = None,
    embed_model: Annotated[
        str | None,
        typer.Option("--embed-model", envvar="WIKIGRAPH_EMBED_MODEL", help="Embedding model name"),
    ] = None,
    base_url: Annotated[
        str | None,
        typer.Option("--base-url", envvar="WIKIGRAPH_BASE_URL", help="LLM provider API base URL"),
    ] = None,
    allow_namespace: Annotated[
        list[str] | None,
        typer.Option("--allow-namespace", help="Restrict MCP access to specified namespace(s) (repeatable)"),
    ] = None,
    allow_source_type: Annotated[
        list[str] | None,
        typer.Option("--allow-source-type", help="Restrict ingest_source to specified source_type(s) (repeatable)"),
    ] = None,
    no_create_namespace: Annotated[
        bool,
        typer.Option("--no-create-namespace", help="Prevent MCP clients from creating new namespaces"),
    ] = False,
    agent_id: Annotated[
        str,
        typer.Option("--agent-id", envvar="WIKIGRAPH_AGENT_ID", help="Default writer_agent_id for MCP calls"),
    ] = "mcp-agent",
    allow_privileged_resolution: Annotated[
        bool,
        typer.Option(
            "--allow-privileged-resolution",
            help="Allow MCP clients to invoke apply_resolution without an approval token",
        ),
    ] = False,
    approval_token: Annotated[
        str | None,
        typer.Option(
            "--approval-token",
            envvar="WIKIGRAPH_APPROVAL_TOKEN",
            help="Operator approval token required to authorize apply_resolution",
        ),
    ] = None,
    require_proposal: Annotated[
        bool,
        typer.Option(
            "--require-proposal",
            help="Require a conflict to have status='proposed' before apply_resolution succeeds",
        ),
    ] = False,
) -> None:
    """Start the WikiGraph MCP Server (stdio for Claude Code/Cursor, or streamable-http/sse)."""
    env_ns = os.environ.get("WIKIGRAPH_ALLOWED_NAMESPACES", "").strip()
    ns_list = list(allow_namespace or [])
    if env_ns:
        ns_list.extend(item.strip() for item in env_ns.split(",") if item.strip())

    valid_source_types = set(get_args(SourceType))
    parsed_source_types: set[SourceType] | None = None
    if allow_source_type:
        invalid = [st for st in allow_source_type if st not in valid_source_types]
        if invalid:
            raise typer.BadParameter(
                f"Invalid source_type(s): {', '.join(invalid)}. "
                f"Allowed values: {', '.join(sorted(valid_source_types))}"
            )
        parsed_source_types = {cast(SourceType, st) for st in allow_source_type}

    policy = MCPAccessPolicy(
        allowed_namespaces=set(ns_list) if ns_list else None,
        allow_namespace_creation=not no_create_namespace,
        allowed_source_types=parsed_source_types,
        default_agent_id=agent_id,
        allow_privileged_resolution=allow_privileged_resolution,
        resolution_approval_token=approval_token,
        require_proposal_before_apply=require_proposal,
    )

    with _build_engine(
        db=db,
        provider=provider,
        model=model,
        base_url=base_url,
        embed_model=embed_model,
    ) as engine:
        server = create_mcp_server(engine=engine, policy=policy)
        if transport == "stdio":
            server.run(transport="stdio")
        elif transport == "streamable-http":
            server.run(transport="streamable-http", host=host, port=port)
        else:
            server.run(transport="sse", host=host, port=port)


@app.command()
def ui(
    db: Annotated[
        Path,
        typer.Option("--db", envvar="WIKIGRAPH_DB", help="SQLite memory database path"),
    ] = Path("wikigraph.db"),
    wiki_dir: Annotated[
        Path | None,
        typer.Option(
            "--wiki-dir",
            envvar="WIKIGRAPH_WIKI_DIR",
            help="Optional Living Wiki directory kept in sync when resolving conflicts",
        ),
    ] = None,
    namespace: Annotated[str, typer.Option("--namespace", "-n")] = "default",
    host: Annotated[str, typer.Option("--host")] = "127.0.0.1",
    port: Annotated[int, typer.Option("--port")] = 8080,
    provider: Annotated[
        str,
        typer.Option("--provider", envvar="WIKIGRAPH_PROVIDER", help="LLM provider (heuristic|openai|ollama)"),
    ] = "heuristic",
    model: Annotated[str | None, typer.Option("--model", envvar="WIKIGRAPH_MODEL")] = None,
    embed_model: Annotated[
        str | None, typer.Option("--embed-model", envvar="WIKIGRAPH_EMBED_MODEL")
    ] = None,
    base_url: Annotated[str | None, typer.Option("--base-url", envvar="WIKIGRAPH_BASE_URL")] = None,
) -> None:
    """Launch the WikiGraph Observatory Web UI (Interactive Graph, Time-Travel, Contradiction Inbox)."""
    import uvicorn

    from wikigraph.web import create_web_app

    with _build_engine(
        db=db,
        provider=provider,
        model=model,
        base_url=base_url,
        embed_model=embed_model,
    ) as engine:
        web_app = create_web_app(
            engine=engine,
            wiki_dir=wiki_dir,
            default_namespace=namespace,
        )
        uvicorn.run(web_app, host=host, port=port)


if __name__ == "__main__":
    app()
