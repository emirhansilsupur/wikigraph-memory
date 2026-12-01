"""High-level MemoryEngine orchestrating ingestion, bi-temporal queries, conflicts, and redaction."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import networkx as nx

from wikigraph.core.graph import build_claim_graph, build_entity_graph
from wikigraph.core.models import (
    ActorType,
    AuthorityRule,
    CandidateClaim,
    CandidateEntity,
    CandidateObservation,
    Cardinality,
    Conflict,
    ConflictStatus,
    ConflictView,
    DomainCategory,
    EntityHistoryResponse,
    EntityMention,
    ExtractionHints,
    IngestResult,
    Observation,
    OverlapMode,
    PredicateSpec,
    QueryResponse,
    RedactionResult,
    ResolutionAction,
    ResolutionProposal,
    ResolutionResult,
    SourceType,
    TraceClaimResponse,
    ValueType,
    WikiExportResult,
)
from wikigraph.core.redaction import redact_source_version as _redact_source_version
from wikigraph.core.registry import (
    compute_canonical_scope_key,
    normalize_alias,
    normalize_qualifiers,
)
from wikigraph.core.store import MemoryStore
from wikigraph.core.temporal import normalize_timestamp, parse_fuzzy_time, utc_now
from wikigraph.llm.base import (
    EmbeddingProvider,
    HashEmbeddingProvider,
    HeuristicLLMProvider,
    LLMProvider,
)
from wikigraph.pipeline.chunker import chunk_document
from wikigraph.pipeline.conflicts import classify_against_existing
from wikigraph.pipeline.extractor import extract_and_verify_chunks, verify_pre_extracted
from wikigraph.pipeline.resolver import EntityResolver


class MemoryEngine:
    """Primary Python SDK entry point for WikiGraph Source-Grounded Temporal Memory."""

    def __init__(
        self,
        db_path: str | Path = ":memory:",
        llm: LLMProvider | None = None,
        embedder: EmbeddingProvider | None = None,
    ) -> None:
        self.store = MemoryStore(db_path=db_path)
        self.llm: LLMProvider = llm if llm is not None else HeuristicLLMProvider()
        self.embedder: EmbeddingProvider = (
            embedder if embedder is not None else HashEmbeddingProvider()
        )
        self.resolver = EntityResolver(
            store=self.store,
            llm=self.llm,
            embedder=self.embedder,
        )

    def close(self) -> None:
        self.store.close()

    def __enter__(self) -> MemoryEngine:
        return self

    def __exit__(self, *args: object) -> None:
        self.close()

    # ------------------------------------------------------------------
    # Ingestion Pipeline (Section 6)
    # ------------------------------------------------------------------

    async def ingest_source(
        self,
        namespace: str,
        uri: str,
        title: str,
        raw_content: str,
        source_type: SourceType = "readme",
        domain_category: DomainCategory = "general",
        source_created_at: str | None = None,
        writer_agent_id: str | None = None,
        metadata: dict[str, Any] | None = None,
        recorded_at: str | None = None,
        max_chunk_chars: int = 2000,
        pre_extracted_claims: list[CandidateClaim] | None = None,
        pre_extracted_entities: list[CandidateEntity] | None = None,
        pre_extracted_observations: list[CandidateObservation] | None = None,
    ) -> IngestResult:
        """Version a source, extract grounded claims/observations, resolve entities, and classify conflicts.

        When any of `pre_extracted_claims`, `pre_extracted_entities`, or `pre_extracted_observations`
        is provided (e.g., extracted directly by Claude Code or Cursor), WikiGraph skips external
        `self.llm.extract(...)` calls while still enforcing the exact same deterministic INV-1
        verbatim grounding verifier, entity resolution, bi-temporal versioning, and conflict rules.
        """
        ns = self.store.ensure_namespace(namespace)
        ts = normalize_timestamp(recorded_at) or utc_now()
        actor_type: ActorType = "agent" if writer_agent_id else "system"
        actor_id = writer_agent_id or "ingest_pipeline"

        source = self.store.get_or_create_source(
            namespace_id=ns.id,
            uri=uri,
            title=title,
            source_type=source_type,
            domain_category=domain_category,
            writer_agent_id=writer_agent_id,
            created_at=ts,
        )
        sv, skipped_duplicate = self.store.create_source_version(
            source_id=source.id,
            raw_content=raw_content,
            source_created_at=source_created_at,
            metadata=metadata,
            recorded_at=ts,
        )
        if skipped_duplicate:
            return IngestResult(
                namespace=ns.slug,
                source_id=source.id,
                source_version_id=sv.id,
                version_no=sv.version_no,
                skipped_duplicate=True,
            )

        use_pre_extracted = (
            pre_extracted_claims is not None
            or pre_extracted_entities is not None
            or pre_extracted_observations is not None
        )
        if use_pre_extracted:
            extractor_model_name = (
                f"caller:{writer_agent_id}" if writer_agent_id else "caller:pre_extracted"
            )
            # Steps 3 & 4 (Zero external LLM): deterministic Verbatim Grounding Verifier (INV-1)
            batch = verify_pre_extracted(
                raw_content,
                claims=pre_extracted_claims,
                entities=pre_extracted_entities,
                observations=pre_extracted_observations,
            )
        else:
            extractor_model_name = self.llm.model_name
            chunks = chunk_document(raw_content, max_chars=max_chunk_chars)
            known_predicates = [p.predicate for p in self.store.list_predicates(ns.id)]
            known_entities = [e.canonical_name for e in self.store.list_entities(ns.id)]
            hints = ExtractionHints(
                namespace=ns.slug,
                source_type=source_type,
                domain_category=domain_category,
                source_created_at=sv.source_created_at,
                known_predicates=known_predicates,
                known_entities=known_entities,
            )

            # Steps 3 & 4: Structured extraction + deterministic Verbatim Grounding Verifier
            batch = await extract_and_verify_chunks(raw_content, chunks, hints, self.llm)

        created_claim_ids: list[str] = []
        corroborated_claim_ids: list[str] = []
        superseded_claim_ids: list[str] = []
        opened_conflict_ids: list[str] = []
        created_observation_ids: list[str] = []
        unregistered_predicates: list[str] = []

        # Step 5: Resolve explicitly extracted entities first so aliases are available
        for cand_ent in batch.entities:
            await self.resolver.resolve(
                namespace_id=ns.id,
                mention=EntityMention(
                    name=cand_ent.name,
                    entity_type=cand_ent.entity_type,
                    aliases=cand_ent.aliases,
                    context=cand_ent.description,
                ),
                source_version_id=sv.id,
            )

        # Record observations (including claims downgraded by the Verbatim Verifier)
        for cand_obs in batch.observations:
            subj_ent = self.store.find_entity_by_alias(ns.id, cand_obs.subject)
            obs = self.store.create_observation(
                namespace_id=ns.id,
                subject_text=cand_obs.subject,
                subject_entity_id=subj_ent.id if subj_ent else None,
                predicate=cand_obs.predicate,
                object_text=cand_obs.object_value,
                statement=cand_obs.statement,
                qualifiers=cand_obs.qualifiers,
                temporal={
                    "raw_valid_from": cand_obs.raw_valid_from,
                    "raw_valid_until": cand_obs.raw_valid_until,
                },
                source_version_id=sv.id,
                writer_agent_id=writer_agent_id,
                confidence=cand_obs.confidence,
                recorded_at=ts,
            )
            created_observation_ids.append(obs.id)

        # Map created statements -> claim_ids for resolving intra-document inferred claims
        statement_to_claim_id: dict[str, str] = {}

        # Steps 6-8: Process verified direct claims
        for item in batch.verified_claims:
            cand = item.claim
            vspan = item.span

            subj_resolved = await self.resolver.resolve(
                namespace_id=ns.id,
                mention=EntityMention(name=cand.subject, entity_type="project"),
                source_version_id=sv.id,
            )

            obj_entity_id: str | None = None
            obj_literal: str | None = None
            if cand.object_is_entity:
                obj_resolved = await self.resolver.resolve(
                    namespace_id=ns.id,
                    mention=EntityMention(
                        name=cand.object_value,
                        entity_type=cand.object_entity_type or "concept",
                    ),
                    source_version_id=sv.id,
                )
                obj_entity_id = obj_resolved.entity.id
            else:
                obj_literal = cand.object_value.strip()

            pred_spec, is_registered = self.store.get_predicate_spec(ns.id, cand.predicate)
            if not is_registered and pred_spec.predicate not in unregistered_predicates:
                unregistered_predicates.append(pred_spec.predicate)

            eff_domain: DomainCategory = (
                cand.domain_category
                if cand.domain_category is not None
                else (pred_spec.domain_category if is_registered else domain_category)
            )
            new_authority = self.store.get_authority_weight(ns.id, eff_domain, source_type)

            norm_quals = normalize_qualifiers(cand.qualifiers)
            scope_key = compute_canonical_scope_key(
                ns.id, subj_resolved.entity.id, pred_spec.predicate, norm_quals
            )

            # INV-3: Parse fuzzy bounds without inventing dates; source_created_at -> observed_at ONLY
            vf = parse_fuzzy_time(cand.raw_valid_from)
            vu = parse_fuzzy_time(cand.raw_valid_until)
            observed_at = sv.source_created_at or sv.recorded_at

            candidates = self.store.get_candidate_claims(
                namespace_id=ns.id,
                subject_entity_id=subj_resolved.entity.id,
                predicate=pred_spec.predicate,
            )

            decisions = classify_against_existing(
                store=self.store,
                predicate_spec=pred_spec,
                new_scope_key=scope_key,
                new_qualifiers=norm_quals,
                new_object_entity_id=obj_entity_id,
                new_object_literal=obj_literal,
                new_valid_from=vf,
                new_valid_until=vu,
                new_source_created_at=sv.source_created_at,
                new_authority=new_authority,
                candidates=candidates,
            )

            # Precompute claim embedding outside SQLite write lock
            claim_embed_text = (
                f"{subj_resolved.entity.canonical_name} {pred_spec.predicate} "
                f"{cand.object_value} {cand.statement}"
            )
            claim_vec = (await self.embedder.embed([claim_embed_text]))[0]

            with self.store.transaction():
                span = self.store.create_evidence_span(
                    source_version_id=sv.id,
                    char_start=vspan.char_start,
                    char_end=vspan.char_end,
                    line_start=vspan.line_start,
                    line_end=vspan.line_end,
                    excerpt=vspan.excerpt,
                    recorded_at=ts,
                )

                # Handle pure corroboration without duplicating the claim
                if len(decisions) == 1 and decisions[0].action == "CORROBORATE":
                    target_id = decisions[0].target_claim_id
                    assert target_id is not None
                    self.store.add_claim_evidence(
                        claim_id=target_id,
                        evidence_span_id=span.id,
                        support_role="corroborating",
                        extractor_model=extractor_model_name,
                        extraction_confidence=cand.confidence,
                        actor_id=actor_id,
                        source_version_id=sv.id,
                        recorded_at=ts,
                    )
                    corroborated_claim_ids.append(target_id)
                    statement_to_claim_id[normalize_alias(cand.statement)] = target_id
                    continue

                has_conflict = any(d.action == "CONFLICT" for d in decisions)
                initial_status = "disputed" if has_conflict else "active"

                new_claim, _ = self.store.create_claim(
                    namespace_id=ns.id,
                    kind="direct",
                    subject_entity_id=subj_resolved.entity.id,
                    predicate=pred_spec.predicate,
                    statement=cand.statement,
                    object_entity_id=obj_entity_id,
                    object_literal=obj_literal,
                    qualifiers=norm_quals,
                    domain_category=eff_domain,
                    status=initial_status,
                    confidence=cand.confidence,
                    valid_from=vf,
                    valid_until=vu,
                    observed_at=observed_at,
                    evidence_span_ids=[span.id],
                    extractor_model=extractor_model_name,
                    actor_type=actor_type,
                    actor_id=actor_id,
                    source_version_id=sv.id,
                    system_time=ts,
                )
                self.store.index_claim_embedding(new_claim.id, ns.id, claim_vec)
                created_claim_ids.append(new_claim.id)
                statement_to_claim_id[normalize_alias(cand.statement)] = new_claim.id

                for dec in decisions:
                    if dec.target_claim_id is None:
                        continue
                    if dec.action == "SUPERSEDE":
                        old_ver = self.store.get_current_claim_version(dec.target_claim_id)
                        # Close old claim's valid_until only with a known date (INV-3)
                        close_until = vf if vf.is_known else (old_ver.valid_until if old_ver else None)
                        self.store.transition_claim_version(
                            claim_id=dec.target_claim_id,
                            new_status="superseded",
                            event_type="SUPERSEDED",
                            actor_type=actor_type,
                            actor_id=actor_id,
                            valid_until=close_until,
                            source_version_id=sv.id,
                            payload={
                                "superseded_by": new_claim.id,
                                "rationale": dec.rationale,
                            },
                            system_time=ts,
                        )
                        self.store.add_claim_relation(
                            namespace_id=ns.id,
                            from_claim_id=new_claim.id,
                            to_claim_id=dec.target_claim_id,
                            relation_type="SUPERSEDES",
                            rationale=dec.rationale,
                            recorded_by=actor_id,
                            recorded_at=ts,
                        )
                        superseded_claim_ids.append(dec.target_claim_id)

                    elif dec.action == "CONFLICT":
                        old_ver = self.store.get_current_claim_version(dec.target_claim_id)
                        if old_ver is not None and old_ver.status == "active":
                            self.store.transition_claim_version(
                                claim_id=dec.target_claim_id,
                                new_status="disputed",
                                event_type="DISPUTED",
                                actor_type=actor_type,
                                actor_id=actor_id,
                                source_version_id=sv.id,
                                payload={
                                    "conflicting_claim_id": new_claim.id,
                                    "conflict_type": dec.conflict_type,
                                },
                                system_time=ts,
                            )
                        self.store.add_claim_relation(
                            namespace_id=ns.id,
                            from_claim_id=new_claim.id,
                            to_claim_id=dec.target_claim_id,
                            relation_type="CONFLICTS_WITH",
                            rationale=dec.rationale,
                            recorded_by=actor_id,
                            recorded_at=ts,
                        )
                        old_claim = self.store.get_claim(dec.target_claim_id)
                        summary = (
                            f"{dec.conflict_type or 'value_contradiction'}: "
                            f"'{new_claim.statement}' conflicts with "
                            f"'{old_claim.statement if old_claim else dec.target_claim_id}'. "
                            f"{dec.rationale}"
                        )
                        conflict = self.store.open_conflict(
                            namespace_id=ns.id,
                            canonical_scope_key=scope_key,
                            conflict_type=dec.conflict_type or "value_contradiction",
                            summary=summary,
                            claim_ids=[dec.target_claim_id, new_claim.id],
                            severity=dec.severity,
                            opened_at=ts,
                        )
                        if conflict.id not in opened_conflict_ids:
                            opened_conflict_ids.append(conflict.id)

                    elif dec.action == "REFINE":
                        self.store.add_claim_relation(
                            namespace_id=ns.id,
                            from_claim_id=new_claim.id,
                            to_claim_id=dec.target_claim_id,
                            relation_type="REFINES",
                            rationale=dec.rationale,
                            recorded_by=actor_id,
                            recorded_at=ts,
                        )

        # Process inferred claims (must resolve >= 1 grounded DERIVED_FROM parent claim)
        for inf_cand in batch.inferred_claims:
            parent_ids = self._resolve_parent_claim_ids(
                ns.id, inf_cand.derived_from_statements, statement_to_claim_id
            )
            if not parent_ids:
                obs = self.store.create_observation(
                    namespace_id=ns.id,
                    subject_text=inf_cand.subject,
                    predicate=inf_cand.predicate,
                    object_text=inf_cand.object_value,
                    statement=inf_cand.statement,
                    qualifiers=inf_cand.qualifiers,
                    source_version_id=sv.id,
                    writer_agent_id=writer_agent_id,
                    confidence=min(inf_cand.confidence, 0.4),
                    recorded_at=ts,
                )
                created_observation_ids.append(obs.id)
                batch.grounding_failures.append(
                    f"Inferred claim parents unresolved: {inf_cand.statement}"
                )
                continue

            subj_resolved = await self.resolver.resolve(
                namespace_id=ns.id,
                mention=EntityMention(name=inf_cand.subject, entity_type="project"),
                source_version_id=sv.id,
            )
            obj_entity_id = None
            obj_literal = None
            if inf_cand.object_is_entity:
                obj_resolved = await self.resolver.resolve(
                    namespace_id=ns.id,
                    mention=EntityMention(
                        name=inf_cand.object_value,
                        entity_type=inf_cand.object_entity_type or "concept",
                    ),
                    source_version_id=sv.id,
                )
                obj_entity_id = obj_resolved.entity.id
            else:
                obj_literal = inf_cand.object_value.strip()

            pred_spec, is_registered = self.store.get_predicate_spec(ns.id, inf_cand.predicate)
            eff_domain = (
                inf_cand.domain_category
                if inf_cand.domain_category is not None
                else (pred_spec.domain_category if is_registered else domain_category)
            )
            inf_vec = (
                await self.embedder.embed(
                    [f"{subj_resolved.entity.canonical_name} {pred_spec.predicate} {inf_cand.statement}"]
                )
            )[0]
            inf_claim, _ = self.store.create_claim(
                namespace_id=ns.id,
                kind="inferred",
                subject_entity_id=subj_resolved.entity.id,
                predicate=pred_spec.predicate,
                statement=inf_cand.statement,
                object_entity_id=obj_entity_id,
                object_literal=obj_literal,
                qualifiers=normalize_qualifiers(inf_cand.qualifiers),
                domain_category=eff_domain,
                status="active",
                confidence=inf_cand.confidence,
                valid_from=parse_fuzzy_time(inf_cand.raw_valid_from),
                valid_until=parse_fuzzy_time(inf_cand.raw_valid_until),
                observed_at=sv.source_created_at or sv.recorded_at,
                derived_from_claim_ids=parent_ids,
                extractor_model=extractor_model_name,
                actor_type=actor_type,
                actor_id=actor_id,
                source_version_id=sv.id,
                system_time=ts,
            )
            self.store.index_claim_embedding(inf_claim.id, ns.id, inf_vec)
            created_claim_ids.append(inf_claim.id)

        return IngestResult(
            namespace=ns.slug,
            source_id=source.id,
            source_version_id=sv.id,
            version_no=sv.version_no,
            skipped_duplicate=False,
            created_claim_ids=created_claim_ids,
            corroborated_claim_ids=corroborated_claim_ids,
            superseded_claim_ids=superseded_claim_ids,
            opened_conflict_ids=opened_conflict_ids,
            created_observation_ids=created_observation_ids,
            grounding_failures=batch.grounding_failures,
            unregistered_predicates=unregistered_predicates,
        )

    def _resolve_parent_claim_ids(
        self,
        namespace_id: str,
        derived_from_statements: list[str],
        local_map: dict[str, str],
    ) -> list[str]:
        resolved: list[str] = []
        for stmt in derived_from_statements:
            # Allow direct claim_id reference or statement match
            if stmt.startswith("clm_") and self.store.get_claim(stmt) is not None:
                resolved.append(stmt)
                continue
            key = normalize_alias(stmt)
            if key in local_map:
                resolved.append(local_map[key])
                continue
            rows = self.store.conn.execute(
                """
                SELECT c.id, c.statement FROM claims c
                JOIN claim_versions cv ON cv.claim_id = c.id AND cv.system_until IS NULL
                WHERE c.namespace_id = ? AND cv.status IN ('active', 'disputed')
                """,
                (namespace_id,),
            ).fetchall()
            for r in rows:
                if normalize_alias(r["statement"]) == key:
                    resolved.append(str(r["id"]))
                    break
        return list(dict.fromkeys(resolved))

    # ------------------------------------------------------------------
    # Observations, Queries, Trace, History, Conflicts
    # ------------------------------------------------------------------

    def record_observation(
        self,
        namespace: str,
        subject: str,
        predicate: str,
        object_value: str,
        statement: str,
        qualifiers: dict[str, str] | None = None,
        writer_agent_id: str | None = None,
        confidence: float = 0.5,
        recorded_at: str | None = None,
    ) -> Observation:
        """Record an unverified agent observation without polluting `claims` (INV-1)."""
        ns = self.store.ensure_namespace(namespace)
        subj_ent = self.store.find_entity_by_alias(ns.id, subject)
        return self.store.create_observation(
            namespace_id=ns.id,
            subject_text=subject,
            subject_entity_id=subj_ent.id if subj_ent else None,
            predicate=predicate,
            object_text=object_value,
            statement=statement,
            qualifiers=qualifiers,
            writer_agent_id=writer_agent_id,
            confidence=confidence,
            recorded_at=recorded_at,
        )

    async def query_memory(
        self,
        namespace: str,
        query: str = "",
        subject_entity_id: str | None = None,
        predicate: str | None = None,
        qualifiers: dict[str, str] | None = None,
        include_observations: bool = False,
        limit: int = 20,
    ) -> QueryResponse:
        """Query current memory state (valid_at=NOW, known_at=NOW)."""
        return await self.query_as_of(
            namespace=namespace,
            query=query,
            valid_at=None,
            known_at=None,
            overlap_mode="plausible",
            subject_entity_id=subject_entity_id,
            predicate=predicate,
            qualifiers=qualifiers,
            include_observations=include_observations,
            limit=limit,
        )

    async def query_as_of(
        self,
        namespace: str,
        query: str = "",
        valid_at: str | None = None,
        known_at: str | None = None,
        overlap_mode: OverlapMode = "plausible",
        subject_entity_id: str | None = None,
        predicate: str | None = None,
        qualifiers: dict[str, str] | None = None,
        include_observations: bool = False,
        limit: int = 20,
    ) -> QueryResponse:
        """Query bi-temporal memory state at `(valid_at, known_at)`."""
        query_vec = (await self.embedder.embed([query]))[0] if query.strip() else None
        return self.store.query_as_of(
            namespace=namespace,
            query=query,
            valid_at=valid_at,
            known_at=known_at,
            overlap_mode=overlap_mode,
            subject_entity_id=subject_entity_id,
            predicate=predicate,
            qualifiers=qualifiers,
            include_observations=include_observations,
            query_vector=query_vec,
            limit=limit,
        )

    def trace_claim(self, claim_id: str) -> TraceClaimResponse:
        return self.store.trace_claim(claim_id)

    def get_entity_history(
        self,
        namespace: str,
        entity_id_or_name: str,
        known_at: str | None = None,
    ) -> EntityHistoryResponse:
        return self.store.get_entity_history(
            namespace=namespace,
            entity_id_or_name=entity_id_or_name,
            known_at=known_at,
        )

    def list_conflicts(
        self,
        namespace: str,
        statuses: tuple[ConflictStatus, ...] = ("open", "proposed"),
    ) -> list[ConflictView]:
        ns = self.store.get_namespace(namespace)
        if ns is None:
            return []
        return self.store.list_conflicts(ns.id, statuses=statuses)

    def propose_resolution(
        self,
        conflict_id: str,
        proposal: ResolutionProposal,
    ) -> Conflict:
        return self.store.propose_resolution(conflict_id, proposal)

    def apply_resolution(
        self,
        conflict_id: str,
        action: ResolutionAction,
        winner_claim_id: str | None = None,
        resolved_by: str = "human",
        resolution_note: str = "",
        actor_type: ActorType = "human",
        system_time: str | None = None,
    ) -> ResolutionResult:
        return self.store.apply_resolution(
            conflict_id=conflict_id,
            action=action,
            winner_claim_id=winner_claim_id,
            resolved_by=resolved_by,
            resolution_note=resolution_note,
            actor_type=actor_type,
            system_time=system_time,
        )

    # ------------------------------------------------------------------
    # Admin / CLI-Only Operations
    # ------------------------------------------------------------------

    def redact_source_version(
        self,
        source_version_id: str,
        reason: str,
        actor_id: str = "admin",
        system_time: str | None = None,
    ) -> RedactionResult:
        return _redact_source_version(
            store=self.store,
            source_version_id=source_version_id,
            reason=reason,
            actor_id=actor_id,
            system_time=system_time,
        )

    def register_predicate(
        self,
        predicate: str,
        cardinality: Cardinality,
        domain_category: DomainCategory = "general",
        value_type: ValueType = "any",
        qualifier_keys: list[str] | None = None,
        description: str = "",
        namespace: str | None = None,
    ) -> PredicateSpec:
        ns_id = self.store.ensure_namespace(namespace).id if namespace else None
        return self.store.register_predicate(
            predicate=predicate,
            cardinality=cardinality,
            domain_category=domain_category,
            value_type=value_type,
            qualifier_keys=qualifier_keys,
            description=description,
            namespace_id=ns_id,
        )

    def configure_authority_rule(
        self,
        domain_category: DomainCategory,
        source_type: SourceType,
        authority_weight: int,
        namespace: str | None = None,
    ) -> AuthorityRule:
        ns_id = self.store.ensure_namespace(namespace).id if namespace else None
        return self.store.configure_authority_rule(
            domain_category=domain_category,
            source_type=source_type,
            authority_weight=authority_weight,
            namespace_id=ns_id,
        )

    def rebuild_indexes(self) -> None:
        self.store.rebuild_fts_indexes()

    def export_wiki(
        self,
        namespace: str,
        output_dir: str | Path,
        *,
        incremental: bool = True,
        known_at: str | None = None,
    ) -> WikiExportResult:
        """Admin/SDK-only: compile deterministic Living Wiki Markdown projection from SQLite SoT."""
        from wikigraph.wiki.compiler import export_wiki as _export_wiki

        return _export_wiki(
            store=self.store,
            namespace=namespace,
            output_dir=output_dir,
            incremental=incremental,
            known_at=known_at,
        )

    def get_claim_graph(self, namespace: str, known_at: str | None = None) -> nx.DiGraph:
        return build_claim_graph(self.store, namespace=namespace, known_at=known_at)

    def get_entity_graph(self, namespace: str, known_at: str | None = None) -> nx.MultiDiGraph:
        return build_entity_graph(self.store, namespace=namespace, known_at=known_at)
