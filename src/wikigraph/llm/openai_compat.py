"""Adapter #1: OpenAI-compatible structured-output LLM & Embedding provider."""

from __future__ import annotations

import json
import os
from typing import Any, TypeVar

import httpx
from pydantic import BaseModel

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

TModel = TypeVar("TModel", bound=BaseModel)

_EXTRACTION_SYSTEM_PROMPT = """You are a precise software-engineering knowledge extraction engine.
Extract ONLY facts explicitly stated in the provided text chunk.

STRICT RULES:
1. PROVENANCE (INV-1): Every item in `claims` MUST include `verbatim_quote` copied character-for-character from the chunk. Never paraphrase `verbatim_quote`.
2. NO INVENTED DATES (INV-3): Put exact temporal expressions from the text in `raw_valid_from` / `raw_valid_until` (e.g., "2026-03-12", "2026 Q1", "March 2026"). If a statement is present-tense with no explicit start date, set `raw_valid_from` to null. NEVER copy `source_created_at` into `raw_valid_from`.
3. SCOPED QUALIFIERS (INV-4): Capture scoping qualifiers like `env` (prod/staging), `service`, `component` (core/analytics), `milestone`, `release`, `surface` whenever mentioned.
4. OBSERVATIONS vs CLAIMS: Put hypotheses, open questions, rumors, or unverified ideas in `observations`, NOT in `claims`.
5. PREDICATES: Prefer known predicates when applicable (`primary_database`, `deployment_platform`, `architecture_style`, `owner`, `target_release_date`, `auth_mechanism`, `api_protocol`, `uses_library`, `depends_on`, `supports_integration`, `deprecated_by`).

Respond strictly as valid JSON matching the requested schema."""

_DISAMBIGUATION_SYSTEM_PROMPT = """You perform high-precision Entity Resolution for software engineering knowledge graphs.
Decide whether the mention refers to one of the candidate entities or is a distinct new entity.
CRITICAL: Avoid false merges. Two services sharing generic words (e.g. 'Auth Service' vs 'Billing Service') are DISTINCT entities. Only merge if they clearly refer to the exact same entity (aliases, acronyms, abbreviations like 'Postgres' == 'PostgreSQL' or 'AuthSvc' == 'Authentication Service').
Respond strictly as valid JSON matching the requested schema."""

_RELATION_SYSTEM_PROMPT = """You classify epistemic relationships between a new software-engineering claim and existing claims on the same subject and predicate.
Valid actions: CORROBORATE, REFINE, COEXIST, SUPERSEDE, CONFLICT.
Respond strictly as valid JSON matching the requested schema."""


class OpenAICompatLLMProvider:
    """OpenAI-compatible structured output adapter (works with OpenAI, OpenRouter, LiteLLM, vLLM, etc.)."""

    def __init__(
        self,
        api_key: str | None = None,
        model: str = "gpt-4o-mini",
        base_url: str = "https://api.openai.com/v1",
        timeout: float = 60.0,
        temperature: float = 0.0,
        client: httpx.AsyncClient | None = None,
    ) -> None:
        self.api_key = api_key or os.environ.get("WIKIGRAPH_API_KEY") or os.environ.get("OPENAI_API_KEY", "")
        self.model_name = model
        self.base_url = base_url.rstrip("/")
        self.timeout = timeout
        self.temperature = temperature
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
            schema_name="extraction_result",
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
            schema_name="resolution_decision",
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
            schema_name="relation_decision",
        )

    async def _call_structured(
        self,
        system_prompt: str,
        user_content: str,
        response_model: type[TModel],
        schema_name: str,
    ) -> TModel:
        if not self.api_key and self._external_client is None:
            raise RuntimeError(
                "OpenAICompatLLMProvider requires api_key (or WIKIGRAPH_API_KEY / OPENAI_API_KEY)"
            )
        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
        }
        schema = response_model.model_json_schema()
        body: dict[str, Any] = {
            "model": self.model_name,
            "temperature": self.temperature,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_content},
            ],
            "response_format": {
                "type": "json_schema",
                "json_schema": {
                    "name": schema_name,
                    "schema": schema,
                },
            },
        }

        data = await self._post_chat(headers, body)
        content = data["choices"][0]["message"]["content"]
        if isinstance(content, dict):
            return response_model.model_validate(content)
        return response_model.model_validate_json(content)

    async def _post_chat(
        self,
        headers: dict[str, str],
        body: dict[str, Any],
    ) -> dict[str, Any]:
        url = f"{self.base_url}/chat/completions"
        if self._external_client is not None:
            resp = await self._external_client.post(url, headers=headers, json=body)
            if resp.status_code == 400 and body.get("response_format", {}).get("type") == "json_schema":
                fallback_body = {**body, "response_format": {"type": "json_object"}}
                resp = await self._external_client.post(url, headers=headers, json=fallback_body)
            resp.raise_for_status()
            return resp.json()

        async with httpx.AsyncClient(timeout=self.timeout) as client:
            resp = await client.post(url, headers=headers, json=body)
            if resp.status_code == 400 and body.get("response_format", {}).get("type") == "json_schema":
                fallback_body = {**body, "response_format": {"type": "json_object"}}
                resp = await client.post(url, headers=headers, json=fallback_body)
            resp.raise_for_status()
            return resp.json()


class OpenAICompatEmbeddingProvider:
    """OpenAI-compatible `/embeddings` adapter."""

    def __init__(
        self,
        api_key: str | None = None,
        model: str = "text-embedding-3-small",
        dimensions: int = 1536,
        base_url: str = "https://api.openai.com/v1",
        timeout: float = 60.0,
        client: httpx.AsyncClient | None = None,
    ) -> None:
        self.api_key = api_key or os.environ.get("WIKIGRAPH_API_KEY") or os.environ.get("OPENAI_API_KEY", "")
        self.model = model
        self.dimensions = dimensions
        self.base_url = base_url.rstrip("/")
        self.timeout = timeout
        self._external_client = client

    async def embed(self, texts: list[str]) -> list[list[float]]:
        if not texts:
            return []
        if not self.api_key and self._external_client is None:
            raise RuntimeError(
                "OpenAICompatEmbeddingProvider requires api_key (or WIKIGRAPH_API_KEY / OPENAI_API_KEY)"
            )
        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
        }
        payload = {"model": self.model, "input": texts}
        url = f"{self.base_url}/embeddings"

        if self._external_client is not None:
            resp = await self._external_client.post(url, headers=headers, json=payload)
            resp.raise_for_status()
            data = resp.json()
        else:
            async with httpx.AsyncClient(timeout=self.timeout) as client:
                resp = await client.post(url, headers=headers, json=payload)
                resp.raise_for_status()
                data = resp.json()

        items = sorted(data["data"], key=lambda x: x["index"])
        vectors = [list(map(float, item["embedding"])) for item in items]
        if vectors:
            self.dimensions = len(vectors[0])
        return vectors
