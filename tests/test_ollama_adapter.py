"""Offline tests for Adapter #2: OllamaLLMProvider and OllamaEmbeddingProvider."""

from __future__ import annotations

import json

import httpx
import pytest

from wikigraph.core.engine import MemoryEngine
from wikigraph.core.models import (
    CandidateClaim,
    ClaimContext,
    Entity,
    EntityMention,
    ExtractionHints,
    SourceChunk,
)
from wikigraph.llm.base import EmbeddingProvider, LLMProvider
from wikigraph.llm.ollama import OllamaEmbeddingProvider, OllamaLLMProvider


def test_ollama_providers_satisfy_protocols() -> None:
    assert isinstance(OllamaLLMProvider(), LLMProvider)
    assert isinstance(OllamaEmbeddingProvider(), EmbeddingProvider)


@pytest.mark.asyncio
async def test_ollama_llm_structured_extract_and_full_engine_ingest() -> None:
    seen_payloads: list[dict] = []

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        seen_payloads.append(body)
        if request.url.path == "/api/chat":
            extraction = {
                "entities": [
                    {"name": "LocalApp", "entity_type": "project", "aliases": [], "description": ""},
                    {"name": "SQLite", "entity_type": "technology", "aliases": [], "description": ""},
                ],
                "claims": [
                    {
                        "subject": "LocalApp",
                        "predicate": "primary_database",
                        "object_value": "SQLite",
                        "object_is_entity": True,
                        "object_entity_type": "technology",
                        "qualifiers": {"env": "prod"},
                        "statement": "LocalApp uses SQLite in production.",
                        "domain_category": "architecture_decision",
                        "raw_valid_from": "2026-03-10",
                        "verbatim_quote": "LocalApp adopted SQLite in production on 2026-03-10.",
                        "confidence": 0.94,
                    }
                ],
                "observations": [],
            }
            return httpx.Response(
                200,
                json={"model": body["model"], "message": {"role": "assistant", "content": json.dumps(extraction)}},
            )
        if request.url.path == "/api/embed":
            inputs = body["input"]
            return httpx.Response(
                200,
                json={"embeddings": [[0.25, 0.5, 0.75, 0.1] for _ in inputs]},
            )
        raise AssertionError(f"Unexpected path: {request.url.path}")

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        llm = OllamaLLMProvider(model="llama3.1:8b", base_url="http://ollama.local:11434", client=client)
        emb = OllamaEmbeddingProvider(
            model="nomic-embed-text", base_url="http://ollama.local:11434", client=client
        )

        with MemoryEngine(llm=llm, embedder=emb) as engine:
            res = await engine.ingest_source(
                namespace="local_demo",
                uri="docs/adr/001.md",
                title="ADR-001",
                raw_content="LocalApp adopted SQLite in production on 2026-03-10.\n",
                source_type="accepted_adr",
                domain_category="architecture_decision",
            )
            assert len(res.created_claim_ids) == 1
            assert emb.dimensions == 4

            q = await engine.query_memory("local_demo", query="SQLite")
            assert len(q.claims) == 1
            assert q.claims[0].object.value == "SQLite"
            assert q.claims[0].qualifiers == {"env": "prod"}
            assert q.epistemic_summary.completeness == "sufficient"

    # Confirm Ollama native JSON schema format was requested on /api/chat
    chat_reqs = [p for p in seen_payloads if "messages" in p]
    assert chat_reqs
    assert isinstance(chat_reqs[0]["format"], dict)
    assert chat_reqs[0]["stream"] is False


@pytest.mark.asyncio
async def test_ollama_llm_schema_fallback_and_markdown_fence_recovery() -> None:
    calls = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        body = json.loads(request.content.decode("utf-8"))
        # Simulate older Ollama server rejecting JSON Schema dict with HTTP 400
        if isinstance(body.get("format"), dict):
            return httpx.Response(400, json={"error": "invalid format"})
        assert body["format"] == "json"
        # Also simulate local model wrapping JSON in a markdown code fence
        fenced = (
            "Here is the JSON:\n```json\n"
            + json.dumps(
                {
                    "matched_entity_id": "ent_pg",
                    "canonical_name": "PostgreSQL",
                    "confidence": 0.96,
                    "rationale": "Postgres is an alias for PostgreSQL.",
                }
            )
            + "\n```"
        )
        return httpx.Response(200, json={"message": {"role": "assistant", "content": fenced}})

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        llm = OllamaLLMProvider(model="qwen2.5:7b", client=client)
        dec = await llm.disambiguate_entity(
            mention=EntityMention(name="Postgres", entity_type="technology"),
            candidates=[
                Entity(
                    id="ent_pg",
                    namespace_id="ns_1",
                    canonical_name="PostgreSQL",
                    entity_type="technology",
                    created_at="2026-01-01T00:00:00Z",
                    updated_at="2026-01-01T00:00:00Z",
                )
            ],
        )
        assert calls == 2
        assert dec.matched_entity_id == "ent_pg"
        assert dec.confidence == pytest.approx(0.96)


@pytest.mark.asyncio
async def test_ollama_classify_relation_and_health_check() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/api/tags":
            return httpx.Response(
                200,
                json={"models": [{"name": "llama3.1:8b"}, {"name": "nomic-embed-text:latest"}]},
            )
        if request.url.path == "/api/chat":
            return httpx.Response(
                200,
                json={
                    "message": {
                        "role": "assistant",
                        "content": json.dumps(
                            {
                                "action": "CONFLICT",
                                "target_claim_id": "clm_old",
                                "conflict_type": "authority_clash",
                                "severity": "high",
                                "rationale": "Lower-authority meeting note disagrees with ADR.",
                            }
                        ),
                    }
                },
            )
        raise AssertionError(f"Unexpected path {request.url.path}")

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        llm = OllamaLLMProvider(model="llama3.1:8b", client=client)
        health = await llm.check_health()
        assert health["ok"] is True
        assert health["model_available"] is True
        assert "llama3.1:8b" in health["installed_models"]

        rel = await llm.classify_relation(
            new_claim=CandidateClaim(
                subject="App",
                predicate="primary_database",
                object_value="DuckDB",
                statement="App uses DuckDB.",
                verbatim_quote="App uses DuckDB.",
            ),
            existing=[
                ClaimContext(
                    claim_id="clm_old",
                    subject_name="App",
                    predicate="primary_database",
                    object_value="SQLite",
                    statement="App uses SQLite.",
                    status="active",
                    authority_weight=100,
                )
            ],
        )
        assert rel.action == "CONFLICT"
        assert rel.target_claim_id == "clm_old"


@pytest.mark.asyncio
async def test_ollama_embedding_legacy_endpoint_fallback() -> None:
    paths_hit: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        paths_hit.append(request.url.path)
        if request.url.path == "/api/embed":
            return httpx.Response(404, json={"error": "not found"})
        if request.url.path == "/api/embeddings":
            body = json.loads(request.content.decode("utf-8"))
            val = float(len(body["prompt"]))
            return httpx.Response(200, json={"embedding": [val, 1.0, 0.5]})
        raise AssertionError(f"Unexpected path {request.url.path}")

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        emb = OllamaEmbeddingProvider(model="nomic-embed-text", client=client)
        vecs = await emb.embed(["alpha", "beta123"])
        assert len(vecs) == 2
        assert vecs[0] == [5.0, 1.0, 0.5]
        assert vecs[1] == [7.0, 1.0, 0.5]
        assert emb.dimensions == 3
        assert paths_hit == ["/api/embed", "/api/embeddings", "/api/embeddings"]


@pytest.mark.asyncio
async def test_ollama_extract_handles_empty_chunk_response() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={"message": {"role": "assistant", "content": '{"entities":[],"claims":[],"observations":[]}'}},
        )

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        llm = OllamaLLMProvider(model="llama3.1:8b", client=client)
        res = await llm.extract(
            chunk=SourceChunk(
                index=0,
                text="Just a heading.",
                char_start=0,
                char_end=15,
                line_start=1,
                line_end=1,
            ),
            schema_hints=ExtractionHints(
                namespace="ns",
                source_type="readme",
                domain_category="general",
            ),
        )
        assert res.claims == []
        assert res.entities == []
