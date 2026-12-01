"""Adapter #2: Local Ollama LLM & Embedding provider (zero external API keys required)."""

from __future__ import annotations

import json
import os
import re
from typing import Any

import httpx
from pydantic import BaseModel, ValidationError

from wikigraph.core.models import (
    CandidateClaim,
    ClaimContext,
    Entity,
    EntityMention,
    ExtractionHints,
    ExtractionResult,
    RelationDecision,
    ResolutionDecision,
    SourceChunk,
)
from wikigraph.llm.openai_compat import (
    _DISAMBIGUATION_SYSTEM_PROMPT,
    _EXTRACTION_SYSTEM_PROMPT,
    _RELATION_SYSTEM_PROMPT,
)

_CODE_FENCE_RE = re.compile(r"```(?:json)?\s*(\{.*?\})\s*```", flags=re.DOTALL | re.IGNORECASE)


def _default_ollama_base_url() -> str:
    raw = (
        os.environ.get("WIKIGRAPH_OLLAMA_HOST")
        or os.environ.get("OLLAMA_HOST")
        or "http://localhost:11434"
    ).strip()
    if raw and not raw.startswith(("http://", "https://")):
        raw = f"http://{raw}"
    return raw.rstrip("/")


def _parse_structured_content[TModel: BaseModel](
    content: Any,
    response_model: type[TModel],
) -> TModel:
    """Parse structured JSON output from local Ollama models with markdown-fence recovery."""
    if isinstance(content, dict):
        return response_model.model_validate(content)

    text = str(content).strip()
    try:
        return response_model.model_validate_json(text)
    except ValidationError:
        pass

    fence_match = _CODE_FENCE_RE.search(text)
    if fence_match:
        try:
            return response_model.model_validate_json(fence_match.group(1))
        except ValidationError:
            pass

    start = text.find("{")
    end = text.rfind("}")
    if start != -1 and end > start:
        return response_model.model_validate_json(text[start : end + 1])

    # Raise the canonical Pydantic error on original text
    return response_model.model_validate_json(text)


class OllamaLLMProvider:
    """Local Ollama `/api/chat` structured-output adapter implementing `LLMProvider`.

    Uses Ollama native JSON Schema constrained decoding (`format: <json_schema>`),
    automatically falling back to `format: "json"` on older Ollama servers.
    """

    def __init__(
        self,
        model: str | None = None,
        base_url: str | None = None,
        timeout: float = 120.0,
        temperature: float = 0.0,
        num_ctx: int | None = None,
        keep_alive: str | None = None,
        client: httpx.AsyncClient | None = None,
    ) -> None:
        self.model_name = model or os.environ.get("WIKIGRAPH_OLLAMA_MODEL", "llama3.1:8b")
        self.base_url = (base_url or _default_ollama_base_url()).rstrip("/")
        self.timeout = timeout
        self.temperature = temperature
        self.num_ctx = num_ctx
        self.keep_alive = keep_alive
        self._external_client = client

    async def extract(
        self,
        chunk: SourceChunk,
        schema_hints: ExtractionHints,
    ) -> ExtractionResult:
        user_payload = {
            "source_type": schema_hints.source_type,
            "domain_category": schema_hints.domain_category,
            "source_created_at": schema_hints.source_created_at,
            "known_predicates": schema_hints.known_predicates,
            "known_entities": schema_hints.known_entities[:40],
            "heading": chunk.heading,
            "chunk_text": chunk.text,
        }
        return await self._call_structured(
            system_prompt=_EXTRACTION_SYSTEM_PROMPT,
            user_content=json.dumps(user_payload, ensure_ascii=False),
            response_model=ExtractionResult,
        )

    async def disambiguate_entity(
        self,
        mention: EntityMention,
        candidates: list[Entity],
    ) -> ResolutionDecision:
        user_payload = {
            "mention": mention.model_dump(),
            "candidates": [
                {
                    "entity_id": c.id,
                    "canonical_name": c.canonical_name,
                    "entity_type": c.entity_type,
                    "description": c.description,
                }
                for c in candidates
            ],
        }
        return await self._call_structured(
            system_prompt=_DISAMBIGUATION_SYSTEM_PROMPT,
            user_content=json.dumps(user_payload, ensure_ascii=False),
            response_model=ResolutionDecision,
        )

    async def classify_relation(
        self,
        new_claim: CandidateClaim,
        existing: list[ClaimContext],
    ) -> RelationDecision:
        user_payload = {
            "new_claim": new_claim.model_dump(),
            "existing_claims": [c.model_dump() for c in existing],
        }
        return await self._call_structured(
            system_prompt=_RELATION_SYSTEM_PROMPT,
            user_content=json.dumps(user_payload, ensure_ascii=False),
            response_model=RelationDecision,
        )

    async def check_health(self) -> dict[str, Any]:
        """Inspect local Ollama daemon status and available models via `/api/tags`."""
        url = f"{self.base_url}/api/tags"
        if self._external_client is not None:
            resp = await self._external_client.get(url)
            resp.raise_for_status()
            data = resp.json()
        else:
            async with httpx.AsyncClient(timeout=min(self.timeout, 10.0)) as client:
                resp = await client.get(url)
                resp.raise_for_status()
                data = resp.json()
        models = [str(m.get("name", "")) for m in data.get("models", []) if isinstance(m, dict)]
        return {
            "ok": True,
            "base_url": self.base_url,
            "configured_model": self.model_name,
            "model_available": any(
                m == self.model_name or m.split(":")[0] == self.model_name.split(":")[0]
                for m in models
            ),
            "installed_models": models,
        }

    async def _call_structured[TModel: BaseModel](
        self,
        system_prompt: str,
        user_content: str,
        response_model: type[TModel],
    ) -> TModel:
        schema = response_model.model_json_schema()
        options: dict[str, Any] = {"temperature": self.temperature}
        if self.num_ctx is not None:
            options["num_ctx"] = self.num_ctx

        body: dict[str, Any] = {
            "model": self.model_name,
            "stream": False,
            "format": schema,
            "options": options,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_content},
            ],
        }
        if self.keep_alive is not None:
            body["keep_alive"] = self.keep_alive

        data = await self._post_chat(body)
        message = data.get("message")
        if isinstance(message, dict) and "content" in message:
            content = message["content"]
        elif "response" in data:
            content = data["response"]
        else:
            raise ValueError(f"Unexpected Ollama /api/chat response payload: {list(data.keys())}")
        return _parse_structured_content(content, response_model)

    async def _post_chat(self, body: dict[str, Any]) -> dict[str, Any]:
        url = f"{self.base_url}/api/chat"
        if self._external_client is not None:
            resp = await self._external_client.post(url, json=body)
            if resp.status_code == 400 and isinstance(body.get("format"), dict):
                fallback_body = {**body, "format": "json"}
                resp = await self._external_client.post(url, json=fallback_body)
            resp.raise_for_status()
            return resp.json()

        async with httpx.AsyncClient(timeout=self.timeout) as client:
            resp = await client.post(url, json=body)
            if resp.status_code == 400 and isinstance(body.get("format"), dict):
                fallback_body = {**body, "format": "json"}
                resp = await client.post(url, json=fallback_body)
            resp.raise_for_status()
            return resp.json()


class OllamaEmbeddingProvider:
    """Local Ollama embedding adapter implementing `EmbeddingProvider`.

    Prefers batch `/api/embed` (Ollama >= 0.3) and seamlessly falls back to legacy
    per-item `/api/embeddings` when `/api/embed` returns HTTP 404.
    """

    def __init__(
        self,
        model: str | None = None,
        dimensions: int = 768,
        base_url: str | None = None,
        timeout: float = 120.0,
        keep_alive: str | None = None,
        client: httpx.AsyncClient | None = None,
    ) -> None:
        self.model = model or os.environ.get("WIKIGRAPH_OLLAMA_EMBED_MODEL", "nomic-embed-text")
        self.dimensions = dimensions
        self.base_url = (base_url or _default_ollama_base_url()).rstrip("/")
        self.timeout = timeout
        self.keep_alive = keep_alive
        self._external_client = client

    async def embed(self, texts: list[str]) -> list[list[float]]:
        if not texts:
            return []

        payload: dict[str, Any] = {"model": self.model, "input": texts}
        if self.keep_alive is not None:
            payload["keep_alive"] = self.keep_alive

        embed_url = f"{self.base_url}/api/embed"
        if self._external_client is not None:
            vectors = await self._embed_with_client(self._external_client, embed_url, payload, texts)
        else:
            async with httpx.AsyncClient(timeout=self.timeout) as client:
                vectors = await self._embed_with_client(client, embed_url, payload, texts)

        if vectors and vectors[0]:
            self.dimensions = len(vectors[0])
        return vectors

    async def _embed_with_client(
        self,
        client: httpx.AsyncClient,
        embed_url: str,
        payload: dict[str, Any],
        texts: list[str],
    ) -> list[list[float]]:
        resp = await client.post(embed_url, json=payload)
        if resp.status_code == 404:
            return await self._embed_legacy(client, texts)
        resp.raise_for_status()
        data = resp.json()
        raw_vecs = data.get("embeddings")
        if not isinstance(raw_vecs, list) or len(raw_vecs) != len(texts):
            raise ValueError(
                f"Ollama /api/embed returned {len(raw_vecs) if isinstance(raw_vecs, list) else 0} "
                f"embeddings for {len(texts)} inputs"
            )
        return [[float(x) for x in vec] for vec in raw_vecs]

    async def _embed_legacy(
        self,
        client: httpx.AsyncClient,
        texts: list[str],
    ) -> list[list[float]]:
        legacy_url = f"{self.base_url}/api/embeddings"
        vectors: list[list[float]] = []
        for text in texts:
            body: dict[str, Any] = {"model": self.model, "prompt": text}
            if self.keep_alive is not None:
                body["keep_alive"] = self.keep_alive
            resp = await client.post(legacy_url, json=body)
            resp.raise_for_status()
            data = resp.json()
            vec = data.get("embedding")
            if not isinstance(vec, list):
                raise ValueError("Ollama /api/embeddings response missing 'embedding' list")
            vectors.append([float(x) for x in vec])
        return vectors
