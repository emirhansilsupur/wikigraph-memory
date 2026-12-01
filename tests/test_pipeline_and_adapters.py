"""Tests for span-preserving chunker, verbatim verifier, OpenAI-compat adapter, and CLI."""

from __future__ import annotations

import json
from pathlib import Path

import httpx
import pytest
from typer.testing import CliRunner

from wikigraph.cli import app
from wikigraph.core.engine import MemoryEngine
from wikigraph.core.models import (
    CandidateClaim,
    Entity,
    EntityMention,
    ExtractionHints,
    ExtractionResult,
)
from wikigraph.llm.base import ScriptedLLMProvider
from wikigraph.llm.openai_compat import (
    OpenAICompatEmbeddingProvider,
    OpenAICompatLLMProvider,
)
from wikigraph.pipeline.chunker import chunk_document
from wikigraph.pipeline.extractor import verify_verbatim_quote


def test_chunker_exact_span_preservation() -> None:
    doc = (
        "# ADR-001: Storage\n\n"
        "We adopt SQLite in WAL mode as the primary database.\n"
        "It supports FTS5 and sqlite-vec.\n\n"
        "## Alternatives\n\n"
        "Neo4j was deferred to later phases.\n"
    )
    chunks = chunk_document(doc, max_chars=90)
    assert len(chunks) >= 2
    for ch in chunks:
        assert doc[ch.char_start : ch.char_end] == ch.text
        assert ch.line_start >= 1
        assert ch.line_end >= ch.line_start


def test_verbatim_verifier_accepts_wrapped_and_rejects_hallucination() -> None:
    doc = (
        "# Storage\n\n"
        "We adopt SQLite in WAL mode\n"
        "as the single source of truth.\n"
    )
    chunks = chunk_document(doc)
    chunk = chunks[0]

    # Exact wrapped whitespace match succeeds and returns exact verbatim slice
    ok = verify_verbatim_quote(
        doc, chunk, "We adopt SQLite in WAL mode as the single source of truth."
    )
    assert ok is not None
    assert doc[ok.char_start : ok.char_end] == ok.excerpt
    assert ok.line_start == 3
    assert ok.line_end == 4

    # Paraphrased / hallucinated quote is rejected deterministically
    bad = verify_verbatim_quote(doc, chunk, "We selected PostgreSQL for WAL storage.")
    assert bad is None


@pytest.mark.asyncio
async def test_hallucinated_quote_downgraded_to_observation_and_duplicate_idempotent() -> None:
    llm = ScriptedLLMProvider(
        responses_by_substring={
            "uses SQLite": ExtractionResult(
                claims=[
                    CandidateClaim(
                        subject="WikiGraph",
                        predicate="primary_database",
                        object_value="SQLite",
                        statement="WikiGraph uses SQLite.",
                        verbatim_quote="WikiGraph uses SQLite.",
                    ),
                    CandidateClaim(
                        subject="WikiGraph",
                        predicate="deployment_platform",
                        object_value="Kubernetes",
                        statement="WikiGraph deploys on Kubernetes.",
                        verbatim_quote="This quote was hallucinated by the LLM.",
                    ),
                ]
            )
        }
    )

    with MemoryEngine(llm=llm) as engine:
        r1 = await engine.ingest_source(
            namespace="wg",
            uri="docs/storage.md",
            title="Storage",
            raw_content="WikiGraph uses SQLite.",
            source_type="accepted_adr",
        )
        assert len(r1.created_claim_ids) == 1
        assert len(r1.grounding_failures) == 1
        assert len(r1.created_observation_ids) == 1

        # Exact duplicate content -> idempotent no-op
        r_dup = await engine.ingest_source(
            namespace="wg",
            uri="docs/storage.md",
            title="Storage",
            raw_content="WikiGraph uses SQLite.",
            source_type="accepted_adr",
        )
        assert r_dup.skipped_duplicate is True
        assert r_dup.source_version_id == r1.source_version_id
        assert r_dup.version_no == 1


@pytest.mark.asyncio
async def test_openai_compat_adapter_with_mock_transport_and_fallback() -> None:
    calls: list[dict[str, object]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        calls.append({"path": request.url.path, "body": body})

        if request.url.path.endswith("/chat/completions"):
            # Simulate endpoint rejecting json_schema once -> adapter falls back to json_object
            if body.get("response_format", {}).get("type") == "json_schema" and len(calls) == 1:
                return httpx.Response(400, json={"error": "json_schema not supported"})
            if "candidates" in body["messages"][1]["content"]:
                payload = {
                    "matched_entity_id": "ent_pg",
                    "canonical_name": "PostgreSQL",
                    "confidence": 0.99,
                    "rationale": "Postgres is alias of PostgreSQL",
                }
            else:
                payload = {
                    "entities": [{"name": "WikiGraph", "entity_type": "project"}],
                    "claims": [
                        {
                            "subject": "WikiGraph",
                            "predicate": "primary_database",
                            "object_value": "SQLite",
                            "statement": "WikiGraph uses SQLite.",
                            "verbatim_quote": "WikiGraph uses SQLite.",
                            "confidence": 0.95,
                        }
                    ],
                    "observations": [],
                }
            return httpx.Response(
                200,
                json={"choices": [{"message": {"content": json.dumps(payload)}}]},
            )

        if request.url.path.endswith("/embeddings"):
            return httpx.Response(
                200,
                json={
                    "data": [
                        {"index": i, "embedding": [0.5, 0.5, 0.5, 0.5]}
                        for i in range(len(body["input"]))
                    ]
                },
            )
        return httpx.Response(404)

    transport = httpx.MockTransport(handler)
    async with httpx.AsyncClient(transport=transport) as client:
        llm = OpenAICompatLLMProvider(
            api_key="test-key",
            model="gpt-4o-mini",
            base_url="https://mock.local/v1",
            client=client,
        )
        embedder = OpenAICompatEmbeddingProvider(
            api_key="test-key",
            base_url="https://mock.local/v1",
            dimensions=4,
            client=client,
        )

        chunk = chunk_document("WikiGraph uses SQLite.")[0]
        hints = ExtractionHints(
            namespace="wg", source_type="accepted_adr", domain_category="architecture_decision"
        )
        extracted = await llm.extract(chunk, hints)
        assert len(extracted.claims) == 1
        assert extracted.claims[0].object_value == "SQLite"
        # Confirmed fallback from json_schema (400) -> json_object (200)
        assert len(calls) == 2

        decision = await llm.disambiguate_entity(
            EntityMention(name="Postgres", entity_type="technology"),
            [
                Entity(
                    id="ent_pg",
                    namespace_id="ns_1",
                    canonical_name="PostgreSQL",
                    entity_type="technology",
                    created_at="2026-01-01T00:00:00.000000Z",
                    updated_at="2026-01-01T00:00:00.000000Z",
                )
            ],
        )
        assert decision.matched_entity_id == "ent_pg"

        vecs = await embedder.embed(["hello", "world"])
        assert len(vecs) == 2
        assert len(vecs[0]) == 4


def test_cli_ingest_query_redact_smoke(tmp_path: Path) -> None:
    runner = CliRunner()
    db_file = tmp_path / "wg.db"
    doc_file = tmp_path / "adr001.md"
    doc_file.write_text(
        "# ADR-001\n\nWikiGraph adopted SQLite as its primary database in 2026-03-12.\n",
        encoding="utf-8",
    )

    res_ingest = runner.invoke(
        app,
        [
            "ingest",
            str(doc_file),
            "--namespace",
            "wg",
            "--source-type",
            "accepted_adr",
            "--domain",
            "architecture_decision",
            "--db",
            str(db_file),
        ],
    )
    assert res_ingest.exit_code == 0, res_ingest.output
    ing_data = json.loads(res_ingest.output)
    assert len(ing_data["created_claim_ids"]) == 1

    res_query = runner.invoke(
        app, ["query", "primary database", "--namespace", "wg", "--db", str(db_file)]
    )
    assert res_query.exit_code == 0, res_query.output
    q_data = json.loads(res_query.output)
    assert q_data["claims"][0]["object"]["value"] == "SQLite"

    res_redact = runner.invoke(
        app,
        [
            "redact",
            ing_data["source_version_id"],
            "--reason",
            "test_cleanup",
            "--db",
            str(db_file),
        ],
    )
    assert res_redact.exit_code == 0, res_redact.output
    red_data = json.loads(res_redact.output)
    assert ing_data["created_claim_ids"][0] in red_data["tombstoned_claim_ids"]
