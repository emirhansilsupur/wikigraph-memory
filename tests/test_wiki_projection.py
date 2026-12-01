"""Phase 3 Living Wiki (Materialized Markdown Projection) tests.

Verifies Phase 3 Exit Criteria and Architecture Invariants:
- INV-1: Every rendered claim bullet carries traceable verbatim evidence footnotes.
- INV-2: Bi-temporal ``known_at`` snapshot exports do not leak future knowledge.
- INV-3: Fuzzy dates preserve intervals without inventing exact dates.
- INV-5: Redaction & tombstoning leave 0% secret leaks across all wiki files & manifest.
- INV-6: Wipe-and-rebuild produces byte-for-byte identical output from SQLite SoT.
- Human Notes Preservation: User edits inside ``<!-- human-notes -->`` survive incremental & full rebuilds.
- Incremental Rebuild: Unchanged entity pages are skipped without rewriting disk files.
"""

from __future__ import annotations

import json
import re
import shutil
from pathlib import Path

import pytest
from typer.testing import CliRunner

from wikigraph.cli import app as cli_app
from wikigraph.core.engine import MemoryEngine
from wikigraph.core.models import (
    CandidateClaim,
    CandidateEntity,
    Entity,
    ExtractionResult,
    ResolutionProposal,
)
from wikigraph.llm.base import HashEmbeddingProvider, ScriptedLLMProvider
from wikigraph.mcp import MCP_EXPOSED_TOOLS
from wikigraph.wiki import (
    MANIFEST_FILENAME,
    assign_entity_slugs,
    extract_human_notes,
    slugify,
)

_FOOTNOTE_REF_RE = re.compile(r"\[\^(ev_[A-Za-z0-9_]+)\]")
_FOOTNOTE_DEF_RE = re.compile(r"^\[\^(ev_[A-Za-z0-9_]+)\]:\s*(.+)$", flags=re.MULTILINE)
_WIKILINK_RE = re.compile(r"\[\[entities/([^\]|]+)\|([^\]]+)\]\]")


def _snapshot_tree(root: Path) -> dict[str, bytes]:
    return {
        str(p.relative_to(root)): p.read_bytes()
        for p in sorted(root.rglob("*"))
        if p.is_file()
    }


async def _populate_rich_namespace(engine: MemoryEngine, ns: str = "wikigraph") -> dict[str, str]:
    """Populate a namespace exercising supersession, conflicts, fuzzy dates, inference & observations."""
    r1 = await engine.ingest_source(
        namespace=ns,
        uri="docs/adr/0001-mongo.md",
        title="ADR-001 MongoDB",
        raw_content="On 2026-01-10 we adopt MongoDB as the primary database for WikiGraph.",
        source_type="accepted_adr",
        domain_category="architecture_decision",
        source_created_at="2026-01-10T09:00:00Z",
        recorded_at="2026-01-10T09:05:00Z",
    )
    r2 = await engine.ingest_source(
        namespace=ns,
        uri="docs/adr/0005-postgres.md",
        title="ADR-005 PostgreSQL",
        raw_content=(
            "Starting 2026-04-01 WikiGraph uses PostgreSQL as its primary database.\n"
            "WikiGraph uses FastAPI for its service API."
        ),
        source_type="accepted_adr",
        domain_category="architecture_decision",
        source_created_at="2026-04-01T10:00:00Z",
        recorded_at="2026-04-01T10:05:00Z",
    )
    r3 = await engine.ingest_source(
        namespace=ns,
        uri="notes/meeting-duckdb.md",
        title="Meeting Note DuckDB",
        raw_content=(
            "In 2026 Q1 the team discussed switching WikiGraph primary database to DuckDB.\n"
            "Target release for WikiGraph v1 is 2026 Q1."
        ),
        source_type="meeting_note",
        domain_category="architecture_decision",
        source_created_at="2026-04-05T14:00:00Z",
        recorded_at="2026-04-05T14:05:00Z",
    )
    r4 = await engine.ingest_source(
        namespace=ns,
        uri="docs/readme-undated.md",
        title="README Overview",
        raw_content="AuthService depends on WikiGraph for memory lookup.",
        source_type="readme",
        domain_category="runtime_behavior",
        source_created_at="2026-04-06T08:00:00Z",
        recorded_at="2026-04-06T08:05:00Z",
    )
    obs = engine.record_observation(
        namespace=ns,
        subject="WikiGraph",
        predicate="deployment_platform",
        object_value="Fly.io",
        statement="Team is informally evaluating Fly.io for staging.",
        writer_agent_id="claude-code",
        confidence=0.45,
        recorded_at="2026-04-07T12:00:00Z",
    )
    return {
        "sv_mongo": r1.source_version_id,
        "sv_pg": r2.source_version_id,
        "sv_meeting": r3.source_version_id,
        "sv_readme": r4.source_version_id,
        "obs_id": obs.id,
        "conflict_id": r3.opened_conflict_ids[0],
        "pg_claim_id": r2.created_claim_ids[0],
    }


def _rich_scripted_llm(
    extra: dict[str, ExtractionResult] | None = None,
) -> ScriptedLLMProvider:
    responses: dict[str, ExtractionResult] = {
            "adopt MongoDB": ExtractionResult(
                entities=[
                    CandidateEntity(
                        name="WikiGraph",
                        entity_type="project",
                        aliases=["WG"],
                        description="Source-grounded temporal memory engine.",
                    ),
                    CandidateEntity(name="MongoDB", entity_type="database"),
                ],
                claims=[
                    CandidateClaim(
                        subject="WikiGraph",
                        predicate="primary_database",
                        object_value="MongoDB",
                        object_is_entity=True,
                        object_entity_type="database",
                        statement="WikiGraph uses MongoDB as primary database.",
                        raw_valid_from="2026-01-10",
                        verbatim_quote="On 2026-01-10 we adopt MongoDB as the primary database for WikiGraph.",
                        confidence=0.95,
                    )
                ],
            ),
            "uses PostgreSQL": ExtractionResult(
                entities=[
                    CandidateEntity(name="PostgreSQL", entity_type="database", aliases=["Postgres"]),
                    CandidateEntity(name="FastAPI", entity_type="library"),
                ],
                claims=[
                    CandidateClaim(
                        subject="WikiGraph",
                        predicate="primary_database",
                        object_value="PostgreSQL",
                        object_is_entity=True,
                        object_entity_type="database",
                        statement="WikiGraph uses PostgreSQL as its primary database.",
                        raw_valid_from="2026-04-01",
                        verbatim_quote="Starting 2026-04-01 WikiGraph uses PostgreSQL as its primary database.",
                        confidence=0.97,
                    ),
                    CandidateClaim(
                        subject="WikiGraph",
                        predicate="uses_library",
                        object_value="FastAPI",
                        object_is_entity=True,
                        object_entity_type="library",
                        statement="WikiGraph uses FastAPI for its service API.",
                        raw_valid_from="2026-04-01",
                        verbatim_quote="WikiGraph uses FastAPI for its service API.",
                        confidence=0.94,
                    ),
                    CandidateClaim(
                        subject="WikiGraph",
                        predicate="architecture_style",
                        object_value="Python API backed by relational SQL",
                        object_is_entity=False,
                        statement="WikiGraph runs a Python API backed by relational SQL.",
                        kind="inferred",
                        derived_from_statements=[
                            "WikiGraph uses PostgreSQL as its primary database.",
                            "WikiGraph uses FastAPI for its service API.",
                        ],
                        confidence=0.82,
                    ),
                ],
            ),
            "switching WikiGraph primary database to DuckDB": ExtractionResult(
                entities=[CandidateEntity(name="DuckDB", entity_type="database")],
                claims=[
                    CandidateClaim(
                        subject="WikiGraph",
                        predicate="primary_database",
                        object_value="DuckDB",
                        object_is_entity=True,
                        object_entity_type="database",
                        statement="WikiGraph primary database proposed as DuckDB.",
                        raw_valid_from="2026 Q1",
                        verbatim_quote="In 2026 Q1 the team discussed switching WikiGraph primary database to DuckDB.",
                        confidence=0.78,
                    ),
                    CandidateClaim(
                        subject="WikiGraph",
                        predicate="target_release_date",
                        object_value="2026 Q1",
                        object_is_entity=False,
                        qualifiers={"release": "v1"},
                        statement="WikiGraph v1 targets release in 2026 Q1.",
                        raw_valid_from="2026 Q1",
                        verbatim_quote="Target release for WikiGraph v1 is 2026 Q1.",
                        confidence=0.85,
                    ),
                ],
            ),
            "AuthService depends on WikiGraph": ExtractionResult(
                entities=[CandidateEntity(name="AuthService", entity_type="service")],
                claims=[
                    CandidateClaim(
                        subject="AuthService",
                        predicate="depends_on",
                        object_value="WikiGraph",
                        object_is_entity=True,
                        object_entity_type="project",
                        statement="AuthService depends on WikiGraph for memory lookup.",
                        raw_valid_from=None,  # Intentionally undated (INV-3)
                        verbatim_quote="AuthService depends on WikiGraph for memory lookup.",
                        confidence=0.91,
                    )
                ],
            ),
    }
    if extra:
        responses.update(extra)
    return ScriptedLLMProvider(responses_by_substring=responses)


@pytest.mark.asyncio
async def test_wiki_deterministic_wipe_and_rebuild(tmp_path: Path) -> None:
    """Exit Criterion #1 & INV-6: deleting wiki and rebuilding produces byte-for-byte identical files."""
    wiki_dir = tmp_path / "wiki"
    with MemoryEngine(
        db_path=tmp_path / "mem.db",
        llm=_rich_scripted_llm(),
        embedder=HashEmbeddingProvider(),
    ) as engine:
        info = await _populate_rich_namespace(engine)
        engine.propose_resolution(
            conflict_id=info["conflict_id"],
            proposal=ResolutionProposal(
                action="accept_winner",
                winner_claim_id=info["pg_claim_id"],
                rationale="Accepted ADR-005 outranks meeting note.",
                proposed_by="claude-code",
            ),
        )

        res1 = engine.export_wiki("wikigraph", wiki_dir)
        assert res1.entity_count >= 5
        assert res1.claim_count >= 6
        assert res1.conflict_count == 1
        assert "index.md" in res1.written_files
        assert "timeline.md" in res1.written_files
        assert "conflicts.md" in res1.written_files
        assert "entities/wikigraph.md" in res1.written_files
        assert (wiki_dir / MANIFEST_FILENAME).exists()

        first_snapshot = _snapshot_tree(wiki_dir)

        # Wipe entire wiki directory and rebuild purely from SQLite SoT
        shutil.rmtree(wiki_dir)
        assert not wiki_dir.exists()

        res2 = engine.export_wiki("wikigraph", wiki_dir)
        second_snapshot = _snapshot_tree(wiki_dir)

        assert res2.written_files == res1.written_files
        assert first_snapshot == second_snapshot


@pytest.mark.asyncio
async def test_wiki_preserves_human_notes_across_incremental_and_full_rebuilds(
    tmp_path: Path,
) -> None:
    """Exit Criterion #2: human notes inside <!-- human-notes --> survive incremental & full rebuilds."""
    wiki_dir = tmp_path / "wiki"
    llm = _rich_scripted_llm(
        extra={
            "uses Redis": ExtractionResult(
                entities=[CandidateEntity(name="Redis", entity_type="database")],
                claims=[
                    CandidateClaim(
                        subject="WikiGraph",
                        predicate="uses_library",
                        object_value="Redis",
                        object_is_entity=True,
                        object_entity_type="database",
                        statement="WikiGraph uses Redis for ephemeral caching.",
                        raw_valid_from="2026-04-10",
                        verbatim_quote="WikiGraph uses Redis for ephemeral caching.",
                        confidence=0.92,
                    )
                ],
            )
        }
    )

    with MemoryEngine(
        db_path=tmp_path / "mem.db",
        llm=llm,
        embedder=HashEmbeddingProvider(),
    ) as engine:
        await _populate_rich_namespace(engine)
        engine.export_wiki("wikigraph", wiki_dir)

        entity_note = (
            "### Maintainer Context\n"
            "- Double-check connection pooling before prod rollout.\n"
            "- Contact @architect for schema reviews."
        )
        timeline_note = "Q2 review scheduled after PostgreSQL benchmark finishes."
        conflict_note = "Waiting for Friday architecture sync to close DuckDB ticket."

        # Inject user notes using standard markers on entity & timeline, and legacy :start/:end on conflicts
        wg_page = wiki_dir / "entities" / "wikigraph.md"
        wg_text = wg_page.read_text(encoding="utf-8")
        wg_page.write_text(
            re.sub(
                r"<!-- human-notes -->.*?<!-- /human-notes -->",
                f"<!-- human-notes -->\n{entity_note}\n<!-- /human-notes -->",
                wg_text,
                flags=re.DOTALL,
            ),
            encoding="utf-8",
        )

        tl_page = wiki_dir / "timeline.md"
        tl_page.write_text(
            re.sub(
                r"<!-- human-notes -->.*?<!-- /human-notes -->",
                f"<!-- human-notes -->\n{timeline_note}\n<!-- /human-notes -->",
                tl_page.read_text(encoding="utf-8"),
                flags=re.DOTALL,
            ),
            encoding="utf-8",
        )

        cnf_page = wiki_dir / "conflicts.md"
        cnf_page.write_text(
            re.sub(
                r"<!-- human-notes -->.*?<!-- /human-notes -->",
                f"<!-- human-notes:start -->\n{conflict_note}\n<!-- human-notes:end -->",
                cnf_page.read_text(encoding="utf-8"),
                flags=re.DOTALL,
            ),
            encoding="utf-8",
        )

        # Ingest new data mutating WikiGraph, timeline, and index
        await engine.ingest_source(
            namespace="wikigraph",
            uri="docs/adr/0006-redis.md",
            title="ADR-006 Redis",
            raw_content="WikiGraph uses Redis for ephemeral caching.",
            source_type="accepted_adr",
            domain_category="runtime_behavior",
            source_created_at="2026-04-10T09:00:00Z",
            recorded_at="2026-04-10T09:05:00Z",
        )

        inc_res = engine.export_wiki("wikigraph", wiki_dir, incremental=True)
        assert "entities/wikigraph.md" in inc_res.written_files
        assert "entities/wikigraph.md" in inc_res.preserved_human_note_files
        assert "timeline.md" in inc_res.preserved_human_note_files
        assert "conflicts.md" in inc_res.preserved_human_note_files

        wg_after = wg_page.read_text(encoding="utf-8")
        assert "WikiGraph uses Redis for ephemeral caching." in wg_after
        assert extract_human_notes(wg_after) == entity_note
        assert extract_human_notes(tl_page.read_text(encoding="utf-8")) == timeline_note
        assert extract_human_notes(cnf_page.read_text(encoding="utf-8")) == conflict_note

        # Full rebuild must ALSO preserve all human notes verbatim
        full_res = engine.export_wiki("wikigraph", wiki_dir, incremental=False)
        assert full_res.skipped_files == []
        assert extract_human_notes(wg_page.read_text(encoding="utf-8")) == entity_note
        assert extract_human_notes(tl_page.read_text(encoding="utf-8")) == timeline_note
        assert extract_human_notes(cnf_page.read_text(encoding="utf-8")) == conflict_note


@pytest.mark.asyncio
async def test_wiki_every_claim_traceable_to_verbatim_evidence_and_wikilinks(
    tmp_path: Path,
) -> None:
    """Exit Criterion #3, INV-1 & INV-3: every rendered claim cites verbatim evidence & valid wikilinks."""
    wiki_dir = tmp_path / "wiki"
    with MemoryEngine(
        db_path=tmp_path / "mem.db",
        llm=_rich_scripted_llm(),
        embedder=HashEmbeddingProvider(),
    ) as engine:
        await _populate_rich_namespace(engine)
        engine.export_wiki("wikigraph", wiki_dir)

        pages = [
            wiki_dir / "timeline.md",
            wiki_dir / "conflicts.md",
            *sorted((wiki_dir / "entities").glob("*.md")),
        ]
        total_claim_bullets = 0
        total_wikilinks = 0

        for page in pages:
            text = page.read_text(encoding="utf-8")
            defined_footnotes = dict(_FOOTNOTE_DEF_RE.findall(text))

            # Every claim bullet across entity pages, timeline, and conflicts must cite >= 1 live span
            for line in text.splitlines():
                if "claim: `clm_" in line:
                    total_claim_bullets += 1
                    refs = _FOOTNOTE_REF_RE.findall(line)
                    assert refs, f"Claim bullet in {page.name} missing footnote citation: {line}"
                    for ev_id in refs:
                        assert ev_id in defined_footnotes, (
                            f"Footnote [^{ev_id}] referenced in {page.name} has no definition"
                        )
                        # Definition must include URI, source type, and non-empty verbatim excerpt
                        assert " — " in defined_footnotes[ev_id]
                        excerpt = defined_footnotes[ev_id].split(" — ", 1)[1].strip()
                        assert excerpt and "[REDACTED]" not in excerpt

            # Every [[entities/<slug>|Label]] wikilink must resolve to an existing file on disk
            for slug, _label in _WIKILINK_RE.findall(text):
                total_wikilinks += 1
                assert (wiki_dir / "entities" / f"{slug}.md").exists(), (
                    f"Broken wikilink [[entities/{slug}|...]] in {page.name}"
                )

        assert total_claim_bullets >= 10
        assert total_wikilinks >= 10

        # Check specific verbatim excerpts, inferred traceability, incoming links & fuzzy dates (INV-3)
        wg_text = (wiki_dir / "entities" / "wikigraph.md").read_text(encoding="utf-8")
        assert "Starting 2026-04-01 WikiGraph uses PostgreSQL as its primary database." in wg_text
        assert "inferred from `clm_" in wg_text
        assert "2026 Q1 [2026-01-01..2026-04-01)" in wg_text
        assert "## Incoming References" in wg_text
        assert "[[entities/authservice|AuthService]]" in wg_text
        assert "## Pending Observations" in wg_text
        assert "Fly.io" in wg_text

        # Undated claim must NOT invent a valid_from date (INV-3)
        timeline_text = (wiki_dir / "timeline.md").read_text(encoding="utf-8")
        assert "## Observed (Valid Time Unspecified)" in timeline_text
        assert "valid: unspecified, observed 2026-04-06" in timeline_text

        # Object entity page (PostgreSQL) must have incoming reference back to WikiGraph
        pg_text = (wiki_dir / "entities" / "postgresql.md").read_text(encoding="utf-8")
        assert "## Incoming References" in pg_text
        assert "[[entities/wikigraph|WikiGraph]]" in pg_text


@pytest.mark.asyncio
async def test_wiki_incremental_rebuild_skips_unchanged_pages(tmp_path: Path) -> None:
    """Incremental rebuild skips untouched files and updates only dirty entity/view pages."""
    wiki_dir = tmp_path / "wiki"
    llm = ScriptedLLMProvider(
        responses_by_substring={
            "Alpha uses Go": ExtractionResult(
                entities=[
                    CandidateEntity(name="Project Alpha", entity_type="project"),
                    CandidateEntity(name="Go", entity_type="language"),
                ],
                claims=[
                    CandidateClaim(
                        subject="Project Alpha",
                        predicate="uses_library",
                        object_value="Go",
                        statement="Project Alpha uses Go.",
                        raw_valid_from="2026-02-01",
                        verbatim_quote="Project Alpha uses Go.",
                    )
                ],
            ),
            "Beta uses Rust": ExtractionResult(
                entities=[
                    CandidateEntity(name="Project Beta", entity_type="project"),
                    CandidateEntity(name="Rust", entity_type="language"),
                ],
                claims=[
                    CandidateClaim(
                        subject="Project Beta",
                        predicate="uses_library",
                        object_value="Rust",
                        statement="Project Beta uses Rust.",
                        raw_valid_from="2026-02-02",
                        verbatim_quote="Project Beta uses Rust.",
                    )
                ],
            ),
            "Alpha uses gRPC": ExtractionResult(
                entities=[CandidateEntity(name="gRPC", entity_type="protocol")],
                claims=[
                    CandidateClaim(
                        subject="Project Alpha",
                        predicate="api_protocol",
                        object_value="gRPC",
                        statement="Project Alpha uses gRPC.",
                        raw_valid_from="2026-03-01",
                        verbatim_quote="Project Alpha uses gRPC.",
                    )
                ],
            ),
        }
    )

    with MemoryEngine(
        db_path=tmp_path / "mem.db",
        llm=llm,
        embedder=HashEmbeddingProvider(),
    ) as engine:
        await engine.ingest_source(
            namespace="eng",
            uri="alpha.md",
            title="Alpha",
            raw_content="Project Alpha uses Go.",
            source_type="readme",
            recorded_at="2026-02-01T10:00:00Z",
        )
        await engine.ingest_source(
            namespace="eng",
            uri="beta.md",
            title="Beta",
            raw_content="Project Beta uses Rust.",
            source_type="readme",
            recorded_at="2026-02-02T10:00:00Z",
        )

        first = engine.export_wiki("eng", wiki_dir, incremental=True)
        assert first.skipped_files == []
        assert "entities/project-alpha.md" in first.written_files
        assert "entities/project-beta.md" in first.written_files

        beta_path = wiki_dir / "entities" / "project-beta.md"
        beta_mtime_before = beta_path.stat().st_mtime_ns

        # Second export with no DB changes must skip every single file
        second = engine.export_wiki("eng", wiki_dir, incremental=True)
        assert second.written_files == []
        assert set(second.skipped_files) == set(first.written_files)
        assert beta_path.stat().st_mtime_ns == beta_mtime_before

        # Mutate only Project Alpha
        await engine.ingest_source(
            namespace="eng",
            uri="alpha-grpc.md",
            title="Alpha gRPC",
            raw_content="Project Alpha uses gRPC.",
            source_type="accepted_adr",
            recorded_at="2026-03-01T10:00:00Z",
        )
        third = engine.export_wiki("eng", wiki_dir, incremental=True)
        assert "entities/project-alpha.md" in third.written_files
        assert "entities/grpc.md" in third.written_files
        assert "timeline.md" in third.written_files
        assert "index.md" in third.written_files
        assert "entities/project-beta.md" in third.skipped_files
        assert "entities/rust.md" in third.skipped_files
        assert "conflicts.md" in third.skipped_files
        assert beta_path.stat().st_mtime_ns == beta_mtime_before


@pytest.mark.asyncio
async def test_wiki_redaction_zero_leak_and_stale_entity_pruning(tmp_path: Path) -> None:
    """INV-5: redacting a source scrubs all secrets from wiki pages, conflicts & manifest."""
    wiki_dir = tmp_path / "wiki"
    secret_token = "TOPSECRET_API_KEY_994812"
    llm = ScriptedLLMProvider(
        responses_by_substring={
            "uses SQLite": ExtractionResult(
                entities=[
                    CandidateEntity(name="CoreApp", entity_type="project"),
                    CandidateEntity(name="SQLite", entity_type="database"),
                ],
                claims=[
                    CandidateClaim(
                        subject="CoreApp",
                        predicate="primary_database",
                        object_value="SQLite",
                        statement="CoreApp uses SQLite.",
                        raw_valid_from="2026-01-15",
                        verbatim_quote="CoreApp uses SQLite.",
                    )
                ],
            ),
            secret_token: ExtractionResult(
                entities=[
                    CandidateEntity(name="SecretVault", entity_type="service"),
                    CandidateEntity(name="OracleSecretDB", entity_type="database"),
                ],
                claims=[
                    CandidateClaim(
                        subject="SecretVault",
                        predicate="primary_database",
                        object_value="OracleSecretDB",
                        statement=f"SecretVault stores {secret_token} in OracleSecretDB.",
                        raw_valid_from="2026-02-01",
                        verbatim_quote=f"SecretVault uses {secret_token} with OracleSecretDB.",
                    ),
                    CandidateClaim(
                        subject="CoreApp",
                        predicate="primary_database",
                        object_value="OracleSecretDB",
                        statement=f"CoreApp leaked {secret_token} to OracleSecretDB.",
                        raw_valid_from="2026-02-01",
                        verbatim_quote=f"CoreApp note mentions {secret_token} and OracleSecretDB.",
                    ),
                ],
            ),
        }
    )

    with MemoryEngine(
        db_path=tmp_path / "mem.db",
        llm=llm,
        embedder=HashEmbeddingProvider(),
    ) as engine:
        await engine.ingest_source(
            namespace="sec",
            uri="docs/adr/0001-sqlite.md",
            title="ADR SQLite",
            raw_content="CoreApp uses SQLite.",
            source_type="accepted_adr",
            domain_category="architecture_decision",
            recorded_at="2026-01-15T10:00:00Z",
        )
        secret_ingest = await engine.ingest_source(
            namespace="sec",
            uri="notes/leak.md",
            title="Accidental Leak",
            raw_content=(
                f"SecretVault uses {secret_token} with OracleSecretDB.\n"
                f"CoreApp note mentions {secret_token} and OracleSecretDB."
            ),
            source_type="meeting_note",
            domain_category="architecture_decision",
            recorded_at="2026-02-01T10:00:00Z",
        )
        assert secret_ingest.opened_conflict_ids

        # Export BEFORE redaction
        engine.export_wiki("sec", wiki_dir, incremental=True)
        secret_entity_page = wiki_dir / "entities" / "secretvault.md"
        assert secret_entity_page.exists()
        assert secret_token in secret_entity_page.read_text(encoding="utf-8")

        # Also add custom human notes to oracle entity to verify safe archiving without leaking secrets
        oracle_page = wiki_dir / "entities" / "oraclesecretdb.md"
        assert oracle_page.exists()
        oracle_note = "Reminder: investigate why this page existed."
        oracle_page.write_text(
            re.sub(
                r"<!-- human-notes -->.*?<!-- /human-notes -->",
                f"<!-- human-notes -->\n{oracle_note}\n<!-- /human-notes -->",
                oracle_page.read_text(encoding="utf-8"),
                flags=re.DOTALL,
            ),
            encoding="utf-8",
        )

        # Redact sensitive source version (INV-5) and incrementally rebuild wiki
        redact_res = engine.redact_source_version(
            secret_ingest.source_version_id,
            reason="pii_secret_leak",
        )
        assert len(redact_res.tombstoned_claim_ids) == 2

        after_res = engine.export_wiki("sec", wiki_dir, incremental=True)
        assert "entities/secretvault.md" in after_res.deleted_files
        assert not secret_entity_page.exists()
        # Oracle page had custom human notes -> archived stub preserves notes with ZERO secret claims
        assert oracle_page.exists()
        assert "entities/oraclesecretdb.md" in after_res.preserved_human_note_files
        assert extract_human_notes(oracle_page.read_text(encoding="utf-8")) == oracle_note

        # Assert 0% secret leak across EVERY file in wiki_dir (including conflicts.md & manifest)
        for path in wiki_dir.rglob("*"):
            if path.is_file():
                content = path.read_text(encoding="utf-8")
                assert secret_token not in content, f"Secret leaked in {path}"
                assert "[REDACTED]" not in content, f"Redacted marker leaked in {path}"

        # Public CoreApp claim must still be intact
        core_text = (wiki_dir / "entities" / "coreapp.md").read_text(encoding="utf-8")
        assert "CoreApp uses SQLite." in core_text


@pytest.mark.asyncio
async def test_wiki_bitemporal_known_at_snapshot(tmp_path: Path) -> None:
    """INV-2: exporting with an earlier known_at reproduces historical system knowledge."""
    wiki_past = tmp_path / "wiki_past"
    wiki_now = tmp_path / "wiki_now"

    with MemoryEngine(
        db_path=tmp_path / "mem.db",
        llm=_rich_scripted_llm(),
        embedder=HashEmbeddingProvider(),
    ) as engine:
        await engine.ingest_source(
            namespace="hist",
            uri="docs/adr/0001-mongo.md",
            title="ADR-001 MongoDB",
            raw_content="On 2026-01-10 we adopt MongoDB as the primary database for WikiGraph.",
            source_type="accepted_adr",
            domain_category="architecture_decision",
            source_created_at="2026-01-10T09:00:00Z",
            recorded_at="2026-01-10T09:05:00Z",
        )
        await engine.ingest_source(
            namespace="hist",
            uri="docs/adr/0005-postgres.md",
            title="ADR-005 PostgreSQL",
            raw_content=(
                "Starting 2026-04-01 WikiGraph uses PostgreSQL as its primary database.\n"
                "WikiGraph uses FastAPI for its service API."
            ),
            source_type="accepted_adr",
            domain_category="architecture_decision",
            source_created_at="2026-04-01T10:00:00Z",
            recorded_at="2026-04-01T10:05:00Z",
        )

        past_res = engine.export_wiki(
            "hist", wiki_past, known_at="2026-02-01T00:00:00Z"
        )
        now_res = engine.export_wiki("hist", wiki_now)

        assert past_res.claim_count == 1
        assert now_res.claim_count == 4

        past_wg = (wiki_past / "entities" / "wikigraph.md").read_text(encoding="utf-8")
        assert "MongoDB" in past_wg
        assert "PostgreSQL" not in past_wg
        assert not (wiki_past / "entities" / "postgresql.md").exists()

        now_wg = (wiki_now / "entities" / "wikigraph.md").read_text(encoding="utf-8")
        assert "PostgreSQL" in now_wg
        assert "## Historical Claims" in now_wg
        assert "superseded by" in now_wg


def test_wiki_slug_collision_determinism_and_turkish_chars() -> None:
    """Slugs fold Unicode/Turkish cleanly and resolve collisions deterministically."""
    assert slugify("Ödeme Servisi") == "odeme-servisi"
    assert slugify("İstatistik & Çıktı") == "istatistik-cikti"
    assert slugify("!!!") == "entity"

    e1 = Entity(
        id="ent_000000000001abcdef",
        namespace_id="ns_1",
        canonical_name="API Gateway",
        entity_type="service",
        created_at="2026-01-01T00:00:00Z",
        updated_at="2026-01-01T00:00:00Z",
    )
    e2 = Entity(
        id="ent_000000000002fedcba",
        namespace_id="ns_1",
        canonical_name="API-Gateway",
        entity_type="service",
        created_at="2026-01-01T00:00:00Z",
        updated_at="2026-01-01T00:00:00Z",
    )
    e3 = Entity(
        id="ent_000000000003112233",
        namespace_id="ns_1",
        canonical_name="SQLite",
        entity_type="database",
        created_at="2026-01-01T00:00:00Z",
        updated_at="2026-01-01T00:00:00Z",
    )

    s_fwd = assign_entity_slugs([e1, e2, e3])
    s_rev = assign_entity_slugs([e3, e2, e1])
    assert s_fwd == s_rev
    assert s_fwd[e3.id] == "sqlite"
    assert s_fwd[e1.id] != s_fwd[e2.id]
    assert s_fwd[e1.id].startswith("api-gateway-")
    assert s_fwd[e2.id].startswith("api-gateway-")


def test_cli_export_wiki_command_and_mcp_exclusion(tmp_path: Path) -> None:
    """CLI `export-wiki` works end-to-end and remains excluded from MCP tool surface."""
    assert "export_wiki" not in MCP_EXPOSED_TOOLS

    db_path = tmp_path / "cli.db"
    doc_path = tmp_path / "adr.md"
    wiki_dir = tmp_path / "wiki_out"
    doc_path.write_text(
        "WikiGraph uses SQLite as its primary database since 2026-03-12.",
        encoding="utf-8",
    )

    runner = CliRunner()
    res_ingest = runner.invoke(
        cli_app,
        [
            "ingest",
            str(doc_path),
            "--namespace",
            "demo",
            "--source-type",
            "accepted_adr",
            "--domain",
            "architecture_decision",
            "--db",
            str(db_path),
        ],
    )
    assert res_ingest.exit_code == 0, res_ingest.output

    res_export = runner.invoke(
        cli_app,
        [
            "export-wiki",
            "--namespace",
            "demo",
            "--out",
            str(wiki_dir),
            "--db",
            str(db_path),
        ],
    )
    assert res_export.exit_code == 0, res_export.output
    payload = json.loads(res_export.output)
    assert payload["namespace"] == "demo"
    assert payload["incremental"] is True
    assert "index.md" in payload["written_files"]
    assert (wiki_dir / "index.md").exists()
    assert (wiki_dir / "timeline.md").exists()
    assert (wiki_dir / "conflicts.md").exists()

    # Incremental second CLI run skips all files
    res_inc = runner.invoke(
        cli_app,
        [
            "export-wiki",
            "--namespace",
            "demo",
            "--out",
            str(wiki_dir),
            "--db",
            str(db_path),
        ],
    )
    assert res_inc.exit_code == 0, res_inc.output
    inc_payload = json.loads(res_inc.output)
    assert inc_payload["written_files"] == []
    assert len(inc_payload["skipped_files"]) >= 3

    # Full rebuild rewrites all files
    res_full = runner.invoke(
        cli_app,
        [
            "export-wiki",
            "--namespace",
            "demo",
            "--out",
            str(wiki_dir),
            "--full",
            "--db",
            str(db_path),
        ],
    )
    assert res_full.exit_code == 0, res_full.output
    full_payload = json.loads(res_full.output)
    assert full_payload["incremental"] is False
    assert full_payload["skipped_files"] == []
    assert len(full_payload["written_files"]) >= 3
