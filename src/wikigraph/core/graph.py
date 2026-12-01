"""Derived in-memory NetworkX graph views loaded from SQLite SoT (INV-6)."""

from __future__ import annotations

import networkx as nx

from wikigraph.core.store import MemoryStore
from wikigraph.core.temporal import normalize_timestamp, utc_now


def build_claim_graph(
    store: MemoryStore,
    namespace: str,
    known_at: str | None = None,
) -> nx.DiGraph:
    """Build a directed claim/relation graph from SQLite (never a secondary SoT)."""
    ns = store.get_namespace(namespace)
    g = nx.DiGraph()
    if ns is None:
        return g

    known_ts = normalize_timestamp(known_at) or utc_now()
    claim_rows = store.conn.execute(
        """
        SELECT c.id, c.kind, c.subject_entity_id, c.predicate, c.statement,
               cv.status, cv.confidence, s_ent.canonical_name AS subject_name
        FROM claims c
        JOIN claim_versions cv ON cv.claim_id = c.id
        JOIN entities s_ent ON s_ent.id = c.subject_entity_id
        WHERE c.namespace_id = ?
          AND cv.system_from <= ?
          AND (cv.system_until IS NULL OR cv.system_until > ?)
          AND cv.status <> 'tombstoned'
        """,
        (ns.id, known_ts, known_ts),
    ).fetchall()

    valid_ids: set[str] = set()
    for r in claim_rows:
        valid_ids.add(r["id"])
        g.add_node(
            r["id"],
            kind=r["kind"],
            subject_entity_id=r["subject_entity_id"],
            subject_name=r["subject_name"],
            predicate=r["predicate"],
            statement=r["statement"],
            status=r["status"],
            confidence=float(r["confidence"]),
        )

    rel_rows = store.conn.execute(
        """
        SELECT from_claim_id, to_claim_id, relation_type, rationale, recorded_at
        FROM claim_relations
        WHERE namespace_id = ? AND recorded_at <= ?
        """,
        (ns.id, known_ts),
    ).fetchall()
    for r in rel_rows:
        if r["from_claim_id"] in valid_ids and r["to_claim_id"] in valid_ids:
            g.add_edge(
                r["from_claim_id"],
                r["to_claim_id"],
                relation_type=r["relation_type"],
                rationale=r["rationale"],
                recorded_at=r["recorded_at"],
            )

    return g


def build_entity_graph(
    store: MemoryStore,
    namespace: str,
    known_at: str | None = None,
) -> nx.MultiDiGraph:
    """Build an entity-level knowledge graph of active/disputed entity-object claims."""
    ns = store.get_namespace(namespace)
    g = nx.MultiDiGraph()
    if ns is None:
        return g

    known_ts = normalize_timestamp(known_at) or utc_now()
    for ent in store.list_entities(ns.id):
        g.add_node(
            ent.id,
            canonical_name=ent.canonical_name,
            entity_type=ent.entity_type,
        )

    rows = store.conn.execute(
        """
        SELECT c.id, c.subject_entity_id, c.predicate, c.object_entity_id,
               cv.status, cv.confidence
        FROM claims c
        JOIN claim_versions cv ON cv.claim_id = c.id
        WHERE c.namespace_id = ?
          AND c.object_entity_id IS NOT NULL
          AND cv.system_from <= ?
          AND (cv.system_until IS NULL OR cv.system_until > ?)
          AND cv.status IN ('active', 'disputed')
        """,
        (ns.id, known_ts, known_ts),
    ).fetchall()
    for r in rows:
        g.add_edge(
            r["subject_entity_id"],
            r["object_entity_id"],
            key=r["id"],
            claim_id=r["id"],
            predicate=r["predicate"],
            status=r["status"],
            confidence=float(r["confidence"]),
        )
    return g


def supersession_chain(graph: nx.DiGraph, claim_id: str) -> list[str]:
    """Return ordered claim IDs from oldest superseded claim to newest superseding claim."""
    if claim_id not in graph:
        return []
    # Walk backwards along SUPERSEDES edges (from_claim SUPERSEDES to_claim)
    chain = [claim_id]
    curr = claim_id
    seen = {curr}
    while True:
        older = [
            dst
            for _, dst, data in graph.out_edges(curr, data=True)
            if data.get("relation_type") == "SUPERSEDES" and dst not in seen
        ]
        if not older:
            break
        curr = older[0]
        seen.add(curr)
        chain.append(curr)

    chain.reverse()
    curr = claim_id
    while True:
        newer = [
            src
            for src, _, data in graph.in_edges(curr, data=True)
            if data.get("relation_type") == "SUPERSEDES" and src not in seen
        ]
        if not newer:
            break
        curr = newer[0]
        seen.add(curr)
        chain.append(curr)
    return chain
