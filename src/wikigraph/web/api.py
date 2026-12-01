"""FastAPI Observatory API for WikiGraph (Graph, Bi-Temporal Time-Travel, Inspector, Inbox).

Enforces:
- INV-1: Verbatim evidence spans surfaced on every claim and contender view.
- INV-2: Bi-temporal graph & inspector queries strictly backed by `MemoryEngine.query_as_of`.
- INV-3: Preserves fuzzy temporal intervals without inventing dates.
- INV-5: Zero redaction leaks across graph, timeline, entity, claim, and conflict endpoints.
- INV-6: NetworkX graph is strictly a derived in-memory view over SQLite SoT; resolving a
  conflict in the Inbox updates SQLite and immediately refreshes the Living Wiki when configured.
"""

from __future__ import annotations

import asyncio
import math
from pathlib import Path
from typing import Annotated, Any

import networkx as nx
from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import FileResponse, HTMLResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from wikigraph.core.engine import MemoryEngine
from wikigraph.core.models import (
    ConflictStatus,
    OverlapMode,
    ResolutionAction,
    ResolutionProposal,
)
from wikigraph.core.temporal import normalize_timestamp, utc_now
from wikigraph.wiki.compiler import WikiCompiler
from wikigraph.wiki.slugs import assign_entity_slugs

_STATIC_DIR = Path(__file__).with_name("static")


class ProposeResolutionBody(BaseModel):
    action: ResolutionAction
    winner_claim_id: str | None = None
    rationale: str = Field(min_length=1)
    proposed_by: str = "observatory-user"


class ResolveConflictBody(BaseModel):
    action: ResolutionAction
    winner_claim_id: str | None = None
    resolved_by: str = "observatory-human"
    resolution_note: str = ""


class WikiExportBody(BaseModel):
    namespace: str = "default"
    incremental: bool = True
    known_at: str | None = None


def _layout_component(
    graph: nx.MultiDiGraph,
    comp_nodes: list[str],
) -> dict[str, list[float]]:
    """Compute a deterministic, collision-free 2D layout for one connected component."""
    m = len(comp_nodes)
    if m == 0:
        return {}
    if m == 1:
        return {comp_nodes[0]: [0.0, 0.0]}
    if m == 2:
        ordered = sorted(comp_nodes, key=lambda nid: (-int(graph.degree(nid)), nid))
        return {ordered[0]: [-0.9, 0.0], ordered[1]: [0.9, 0.0]}

    # Sort by degree descending so primary hubs sit at the center and leaves fan out cleanly
    ordered = sorted(comp_nodes, key=lambda nid: (-int(graph.degree(nid)), nid))
    pos: dict[str, list[float]] = {}

    top_deg = int(graph.degree(ordered[0]))
    is_hub_dominated = m >= 5 and top_deg >= max(3, int(m * 0.45))

    if is_hub_dominated:
        # Place primary hub at center and distribute remaining nodes across staggered concentric rings
        pos[ordered[0]] = [0.0, 0.0]
        rest = ordered[1:]
        ring_idx = 0
        cursor = 0
        while cursor < len(rest):
            ring_capacity = 8 + ring_idx * 6
            ring_slice = rest[cursor : cursor + ring_capacity]
            radius = 1.45 + ring_idx * 1.25
            phase = (math.pi / max(len(ring_slice), 1)) if ring_idx % 2 == 1 else 0.0
            for i, nid in enumerate(ring_slice):
                angle = (2.0 * math.pi * i) / len(ring_slice) - math.pi / 2.0 + phase
                pos[nid] = [radius * math.cos(angle) * 1.18, radius * math.sin(angle)]
            cursor += len(ring_slice)
            ring_idx += 1
    else:
        # Multi-ring radial seed to avoid single-ring crowding on medium/large components
        ring_idx = 0
        cursor = 0
        while cursor < m:
            ring_capacity = min(m - cursor, 10 + ring_idx * 8)
            ring_slice = ordered[cursor : cursor + ring_capacity]
            radius = 1.15 + ring_idx * 1.25
            phase = (math.pi / max(len(ring_slice), 1)) if ring_idx % 2 == 1 else 0.0
            for i, nid in enumerate(ring_slice):
                angle = (2.0 * math.pi * i) / len(ring_slice) - math.pi / 2.0 + phase
                pos[nid] = [radius * math.cos(angle) * 1.18, radius * math.sin(angle)]
            cursor += len(ring_slice)
            ring_idx += 1

    # Unique undirected edges inside this component
    comp_set = set(ordered)
    undirected_edges: set[tuple[str, str]] = set()
    for u, v in graph.edges():
        if u != v and u in comp_set and v in comp_set:
            a, b = (u, v) if u < v else (v, u)
            undirected_edges.add((a, b))

    # Deterministic Fruchterman-Reingold force iterations with horizontal label aspect ratio
    k = 1.28
    iterations = 75 if m <= 80 else 35
    temp = 0.35

    for _ in range(iterations):
        disp: dict[str, list[float]] = {nid: [0.0, 0.0] for nid in ordered}

        # Repulsive forces (elliptical scaling gives extra room for horizontal node labels)
        for i in range(m):
            u = ordered[i]
            ux, uy = pos[u]
            for j in range(i + 1, m):
                v = ordered[j]
                dx = (ux - pos[v][0]) * 0.82
                dy = uy - pos[v][1]
                dist = math.hypot(dx, dy) or 1e-4
                force = (k * k) / dist
                fx = (dx / dist) * force * 1.22
                fy = (dy / dist) * force
                disp[u][0] += fx
                disp[u][1] += fy
                disp[v][0] -= fx
                disp[v][1] -= fy

        # Attractive forces along edges
        for u, v in undirected_edges:
            dx = pos[u][0] - pos[v][0]
            dy = pos[u][1] - pos[v][1]
            dist = math.hypot(dx, dy) or 1e-4
            force = (dist * dist) / max(k * 1.15, 1e-4)
            fx = (dx / dist) * force
            fy = (dy / dist) * force
            disp[u][0] -= fx
            disp[u][1] -= fy
            disp[v][0] += fx
            disp[v][1] += fy

        # Gentle centering gravity
        for nid in ordered:
            disp[nid][0] -= pos[nid][0] * 0.05
            disp[nid][1] -= pos[nid][1] * 0.05

        for nid in ordered:
            dx, dy = disp[nid]
            mag = math.hypot(dx, dy) or 1e-4
            step = min(mag, temp)
            pos[nid][0] += (dx / mag) * step
            pos[nid][1] += (dy / mag) * step

        temp *= 0.94

    # Deterministic elliptical minimum-spacing pass so no two nodes ever stack
    min_rx = 1.25
    min_ry = 0.90
    for _ in range(36):
        moved = False
        for i in range(m):
            u = ordered[i]
            for j in range(i + 1, m):
                v = ordered[j]
                dx = pos[u][0] - pos[v][0]
                dy = pos[u][1] - pos[v][1]
                nx_d = dx / min_rx
                ny_d = dy / min_ry
                ellip_dist = math.hypot(nx_d, ny_d)
                if ellip_dist < 1.0:
                    if ellip_dist < 1e-4:
                        angle = ((i * 7 + j * 13) % 360) * math.pi / 180.0
                        ux_push, uy_push = math.cos(angle), math.sin(angle)
                        overlap = 1.0
                    else:
                        ux_push = nx_d / ellip_dist
                        uy_push = ny_d / ellip_dist
                        overlap = 1.0 - ellip_dist
                    push = overlap * 0.52
                    pos[u][0] += ux_push * min_rx * push
                    pos[u][1] += uy_push * min_ry * push
                    pos[v][0] -= ux_push * min_rx * push
                    pos[v][1] -= uy_push * min_ry * push
                    moved = True
        if not moved:
            break

    return pos


def _compute_deterministic_layout(graph: nx.MultiDiGraph) -> dict[str, tuple[float, float]]:
    """Compute deterministic, component-aware, collision-free [0.08, 0.92] 2D coordinates."""
    nodes = sorted(graph.nodes())
    n = len(nodes)
    if n == 0:
        return {}
    if n == 1:
        return {nodes[0]: (0.5, 0.5)}

    undirected = graph.to_undirected()
    components = [sorted(c) for c in nx.connected_components(undirected)]
    components.sort(key=lambda c: (-len(c), c[0]))

    # Lay out each connected component independently and shelf-pack them cleanly without overlap
    comp_boxes: list[tuple[dict[str, list[float]], float, float]] = []
    total_area = 0.0
    for comp in components:
        local = _layout_component(graph, comp)
        xs = [p[0] for p in local.values()]
        ys = [p[1] for p in local.values()]
        min_x, max_x = min(xs), max(xs)
        min_y, max_y = min(ys), max(ys)
        w = max(max_x - min_x, 0.9)
        h = max(max_y - min_y, 0.7)
        shifted = {nid: [p[0] - min_x, p[1] - min_y] for nid, p in local.items()}
        comp_boxes.append((shifted, w, h))
        total_area += (w + 1.4) * (h + 1.2)

    target_row_w = max(math.sqrt(total_area) * 1.35, comp_boxes[0][1] + 0.1)
    gap_x = 1.45
    gap_y = 1.25
    cursor_x = 0.0
    cursor_y = 0.0
    row_height = 0.0
    packed: dict[str, list[float]] = {}

    for shifted, w, h in comp_boxes:
        if cursor_x > 0.0 and cursor_x + w > target_row_w:
            cursor_x = 0.0
            cursor_y += row_height + gap_y
            row_height = 0.0
        for nid, (lx, ly) in shifted.items():
            packed[nid] = [cursor_x + lx, cursor_y + ly]
        cursor_x += w + gap_x
        row_height = max(row_height, h)

    # Normalize into [0.08, 0.92] x [0.10, 0.90]
    xs = [p[0] for p in packed.values()]
    ys = [p[1] for p in packed.values()]
    min_x, max_x = min(xs), max(xs)
    min_y, max_y = min(ys), max(ys)
    span_x = max(max_x - min_x, 1e-4)
    span_y = max(max_y - min_y, 1e-4)

    result: dict[str, tuple[float, float]] = {}
    for nid, (x, y) in packed.items():
        nx_coord = 0.08 + ((x - min_x) / span_x) * 0.84 if max_x > min_x else 0.5
        ny_coord = 0.10 + ((y - min_y) / span_y) * 0.80 if max_y > min_y else 0.5
        result[nid] = (round(nx_coord, 5), round(ny_coord, 5))
    return result


def _clean_opt_str(value: str | None) -> str | None:
    if value is None:
        return None
    stripped = value.strip()
    return stripped if stripped else None


def _namespace_slug_by_id(engine: MemoryEngine, namespace_id: str) -> str | None:
    row = engine.store.conn.execute(
        "SELECT slug FROM namespaces WHERE id = ?",
        (namespace_id,),
    ).fetchone()
    return str(row["slug"]) if row is not None else None


def create_web_app(
    engine: MemoryEngine,
    *,
    wiki_dir: str | Path | None = None,
    default_namespace: str = "default",
) -> FastAPI:
    """Create the FastAPI Observatory app backed by SQLite SoT and optional Living Wiki sync."""
    app = FastAPI(
        title="WikiGraph Observatory",
        version="0.1.0",
        description="Source-Grounded Bi-Temporal Memory Observatory, Graph & Contradiction Inbox",
    )
    write_lock = asyncio.Lock()
    resolved_wiki_dir: Path | None = Path(wiki_dir) if wiki_dir is not None else None

    if _STATIC_DIR.exists():
        app.mount("/static", StaticFiles(directory=str(_STATIC_DIR)), name="static")

    def _maybe_sync_wiki(namespace_slug: str) -> dict[str, Any] | None:
        if resolved_wiki_dir is None:
            return None
        res = engine.export_wiki(
            namespace=namespace_slug,
            output_dir=resolved_wiki_dir,
            incremental=True,
        )
        return res.model_dump()

    @app.get("/", response_class=HTMLResponse)
    async def index_page() -> Any:
        index_file = _STATIC_DIR / "index.html"
        if not index_file.exists():
            return HTMLResponse(
                "<h1>WikiGraph Observatory</h1><p>Static UI bundle not found.</p>",
                status_code=200,
            )
        return FileResponse(index_file)

    @app.get("/api/health")
    async def health() -> dict[str, Any]:
        return {
            "status": "ok",
            "default_namespace": default_namespace,
            "wiki_enabled": resolved_wiki_dir is not None,
            "wiki_dir": str(resolved_wiki_dir) if resolved_wiki_dir is not None else None,
            "llm_model": engine.llm.model_name,
            "db_path": engine.store.db_path,
        }

    @app.get("/api/namespaces")
    async def list_namespaces() -> dict[str, Any]:
        rows = engine.store.conn.execute(
            "SELECT id, slug, name, created_at FROM namespaces ORDER BY slug ASC"
        ).fetchall()
        compiler = WikiCompiler(engine.store)
        items: list[dict[str, Any]] = []
        for r in rows:
            slug = str(r["slug"])
            snap = compiler._load_snapshot(namespace=slug, known_at=None)
            open_conflicts = sum(1 for c in snap.conflicts if c.status in ("open", "proposed"))
            active_claims = sum(
                1 for rec in snap.claims.values() if rec.version.status == "active"
            )
            disputed_claims = sum(
                1 for rec in snap.claims.values() if rec.version.status == "disputed"
            )
            items.append(
                {
                    "id": str(r["id"]),
                    "slug": slug,
                    "name": str(r["name"]),
                    "created_at": str(r["created_at"]),
                    "entity_count": len(snap.entities),
                    "claim_count": len(snap.claims),
                    "active_claim_count": active_claims,
                    "disputed_claim_count": disputed_claims,
                    "open_conflict_count": open_conflicts,
                    "source_count": snap.source_count,
                }
            )
        return {
            "default_namespace": default_namespace,
            "namespaces": items,
        }

    @app.get("/api/timeline-bounds")
    async def timeline_bounds(
        namespace: str = Query(default=default_namespace),
    ) -> dict[str, Any]:
        """Return chronological milestones (non-redacted, non-tombstoned) for Time-Travel slider."""
        ns = engine.store.get_namespace(namespace)
        if ns is None:
            raise HTTPException(status_code=404, detail=f"Namespace not found: {namespace}")

        compiler = WikiCompiler(engine.store)
        snap = compiler._load_snapshot(namespace=namespace, known_at=None)
        live_claim_ids = set(snap.claims.keys())

        milestones_by_key: dict[tuple[str, str], dict[str, Any]] = {}
        valid_points: set[str] = set()
        known_points: set[str] = set()

        def add_milestone(ts: str | None, label: str, kind: str, axis: str) -> None:
            norm = normalize_timestamp(ts)
            if not norm:
                return
            if axis in ("valid", "both"):
                valid_points.add(norm)
            if axis in ("known", "both"):
                known_points.add(norm)
            key = (norm, kind)
            if key not in milestones_by_key:
                milestones_by_key[key] = {
                    "timestamp": norm,
                    "date": norm[:10],
                    "label": label,
                    "kind": kind,
                    "axis": axis,
                }

        # Collect version timestamps strictly for non-tombstoned live claims (INV-5)
        if live_claim_ids:
            placeholders = ",".join("?" for _ in live_claim_ids)
            ver_rows = engine.store.conn.execute(
                f"""
                SELECT cv.claim_id, cv.status, cv.valid_from_start, cv.valid_from_end,
                       cv.valid_from_raw, cv.valid_until_start, cv.valid_until_raw,
                       cv.observed_at, cv.system_from, c.predicate,
                       s_ent.canonical_name AS subject_name
                FROM claim_versions cv
                JOIN claims c ON c.id = cv.claim_id
                JOIN entities s_ent ON s_ent.id = c.subject_entity_id
                WHERE cv.claim_id IN ({placeholders})
                  AND cv.status <> 'tombstoned'
                ORDER BY cv.system_from ASC
                """,
                tuple(sorted(live_claim_ids)),
            ).fetchall()

            for r in ver_rows:
                subj = str(r["subject_name"])
                pred = str(r["predicate"])
                if r["valid_from_start"]:
                    raw = r["valid_from_raw"] or str(r["valid_from_start"])[:10]
                    add_milestone(
                        str(r["valid_from_start"]),
                        f"{subj} · {pred} starts ({raw})",
                        "valid_from",
                        "valid",
                    )
                if r["valid_until_start"]:
                    raw_u = r["valid_until_raw"] or str(r["valid_until_start"])[:10]
                    add_milestone(
                        str(r["valid_until_start"]),
                        f"{subj} · {pred} ends ({raw_u})",
                        "valid_until",
                        "valid",
                    )
                if r["observed_at"]:
                    add_milestone(
                        str(r["observed_at"]),
                        f"Observed {subj} · {pred}",
                        "observed",
                        "valid",
                    )
                if r["system_from"]:
                    add_milestone(
                        str(r["system_from"]),
                        f"Recorded {subj} · {pred} ({r['status']})",
                        "system_event",
                        "known",
                    )

        # Non-redacted source version ingestion times
        sv_rows = engine.store.conn.execute(
            """
            SELECT sv.recorded_at, sv.source_created_at, s.title
            FROM source_versions sv
            JOIN sources s ON s.id = sv.source_id
            WHERE s.namespace_id = ? AND sv.is_redacted = 0
            ORDER BY sv.recorded_at ASC
            """,
            (ns.id,),
        ).fetchall()
        for r in sv_rows:
            title = str(r["title"])
            if r["source_created_at"]:
                add_milestone(
                    str(r["source_created_at"]),
                    f"Source authored: {title}",
                    "source_created",
                    "valid",
                )
            if r["recorded_at"]:
                add_milestone(
                    str(r["recorded_at"]),
                    f"Ingested: {title}",
                    "source_recorded",
                    "known",
                )

        # Safe conflicts
        for cnf in snap.conflicts:
            add_milestone(cnf.opened_at, f"Conflict opened ({cnf.conflict_type})", "conflict", "known")
            if cnf.resolved_at:
                add_milestone(cnf.resolved_at, f"Conflict {cnf.status}", "conflict_resolved", "known")

        all_points = sorted(valid_points | known_points)
        now_ts = utc_now()
        milestones = sorted(milestones_by_key.values(), key=lambda m: (m["timestamp"], m["kind"]))

        return {
            "namespace": ns.slug,
            "now": now_ts,
            "min_timestamp": all_points[0] if all_points else now_ts,
            "max_timestamp": max(all_points[-1], now_ts) if all_points else now_ts,
            "valid_axis_points": sorted(valid_points),
            "known_axis_points": sorted(known_points),
            "milestones": milestones,
        }

    @app.get("/api/graph")
    async def get_graph(
        namespace: Annotated[str, Query()] = default_namespace,
        valid_at: Annotated[str | None, Query()] = None,
        known_at: Annotated[str | None, Query()] = None,
        overlap_mode: Annotated[OverlapMode, Query()] = "plausible",
        query: Annotated[str, Query()] = "",
        predicate: Annotated[str | None, Query()] = None,
    ) -> dict[str, Any]:
        """Build NetworkX bi-temporal knowledge graph strictly consistent with `query_as_of`."""
        ns = engine.store.get_namespace(namespace)
        if ns is None:
            raise HTTPException(status_code=404, detail=f"Namespace not found: {namespace}")

        v_at = _clean_opt_str(valid_at)
        k_at = _clean_opt_str(known_at)
        q_text = query.strip()
        pred_filter = _clean_opt_str(predicate)

        query_res = await engine.query_as_of(
            namespace=namespace,
            query=q_text,
            valid_at=v_at,
            known_at=k_at,
            overlap_mode=overlap_mode,
            predicate=pred_filter,
            include_observations=True,
            limit=1000,
        )

        # Load sanitized snapshot at known_at for entity metadata, slugs, and safe conflict status
        compiler = WikiCompiler(engine.store)
        snap = compiler._load_snapshot(namespace=namespace, known_at=k_at)
        safe_conflict_by_id = {c.conflict_id: c for c in snap.conflicts}
        safe_open_conflict_claims: set[str] = set()
        safe_conflicts_for_response: list[dict[str, Any]] = []
        matched_claim_ids = {c.claim_id for c in query_res.claims}

        for sc in snap.conflicts:
            if sc.status in ("open", "proposed") and (set(sc.claim_ids) & matched_claim_ids):
                safe_open_conflict_claims.update(sc.claim_ids)
                safe_conflicts_for_response.append(
                    {
                        "conflict_id": sc.conflict_id,
                        "status": sc.status,
                        "conflict_type": sc.conflict_type,
                        "severity": sc.severity,
                        "summary": sc.summary,
                        "claim_ids": sc.claim_ids,
                        "proposed_resolution": sc.proposed_resolution,
                        "proposed_by": sc.proposed_by,
                    }
                )

        # Build derived NetworkX MultiDiGraph strictly from query_as_of results (INV-2 & INV-6)
        nx_graph = nx.MultiDiGraph()
        entity_stats: dict[str, dict[str, Any]] = {}

        def ensure_node(entity_id: str, fallback_name: str) -> None:
            if entity_id in entity_stats:
                return
            ent = snap.entities.get(entity_id) or engine.store.get_entity(entity_id)
            canonical = ent.canonical_name if ent is not None else fallback_name
            etype = ent.entity_type if ent is not None else "concept"
            entity_stats[entity_id] = {
                "id": entity_id,
                "canonical_name": canonical,
                "entity_type": etype,
                "slug": snap.entity_slugs.get(entity_id, ""),
                "active_claim_count": 0,
                "disputed_claim_count": 0,
                "superseded_claim_count": 0,
                "incoming_claim_count": 0,
                "has_open_conflict": False,
                "literal_claims": [],
            }
            nx_graph.add_node(entity_id, canonical_name=canonical, entity_type=etype)

        edges: list[dict[str, Any]] = []
        for cv in query_res.claims:
            subj_id = cv.subject.entity_id
            ensure_node(subj_id, cv.subject.canonical_name)
            st = entity_stats[subj_id]

            if cv.status == "active":
                st["active_claim_count"] += 1
            elif cv.status == "disputed":
                st["disputed_claim_count"] += 1
            elif cv.status == "superseded":
                st["superseded_claim_count"] += 1

            claim_in_conflict = cv.claim_id in safe_open_conflict_claims or cv.status == "disputed"
            if claim_in_conflict:
                st["has_open_conflict"] = True

            if cv.object.entity_id is not None:
                obj_id = cv.object.entity_id
                ensure_node(obj_id, cv.object.value)
                entity_stats[obj_id]["incoming_claim_count"] += 1
                if claim_in_conflict:
                    entity_stats[obj_id]["has_open_conflict"] = True

                nx_graph.add_edge(
                    subj_id,
                    obj_id,
                    key=cv.claim_id,
                    claim_id=cv.claim_id,
                    predicate=cv.predicate,
                    status=cv.status,
                    confidence=cv.confidence,
                )
                edges.append(
                    {
                        "id": cv.claim_id,
                        "claim_id": cv.claim_id,
                        "source": subj_id,
                        "source_name": cv.subject.canonical_name,
                        "target": obj_id,
                        "target_name": cv.object.value,
                        "predicate": cv.predicate,
                        "statement": cv.statement,
                        "kind": cv.kind,
                        "status": cv.status,
                        "confidence": cv.confidence,
                        "certainty": cv.temporal.certainty,
                        "qualifiers": cv.qualifiers,
                        "temporal": cv.temporal.model_dump(),
                        "evidence_count": len(cv.evidence),
                        "has_conflict": claim_in_conflict,
                    }
                )
            else:
                st["literal_claims"].append(
                    {
                        "claim_id": cv.claim_id,
                        "predicate": cv.predicate,
                        "value": cv.object.value,
                        "status": cv.status,
                        "certainty": cv.temporal.certainty,
                        "qualifiers": cv.qualifiers,
                    }
                )

        # Assign fallback slugs if any entity appeared outside snap.entity_slugs
        missing_slugs = [
            engine.store.get_entity(eid)
            for eid, st in entity_stats.items()
            if not st["slug"]
        ]
        valid_missing = [e for e in missing_slugs if e is not None]
        if valid_missing:
            extra_slugs = assign_entity_slugs(valid_missing)
            for eid, slug in extra_slugs.items():
                entity_stats[eid]["slug"] = slug

        coords = _compute_deterministic_layout(nx_graph)
        nodes: list[dict[str, Any]] = []
        for eid in sorted(
            entity_stats,
            key=lambda x: (entity_stats[x]["canonical_name"].lower(), x),
        ):
            st = entity_stats[eid]
            x, y = coords.get(eid, (0.5, 0.5))
            nodes.append(
                {
                    **st,
                    "x": x,
                    "y": y,
                    "degree": int(nx_graph.degree(eid)),
                    "in_degree": int(nx_graph.in_degree(eid)),
                    "out_degree": int(nx_graph.out_degree(eid)),
                }
            )

        undirected = nx_graph.to_undirected()
        comp_count = nx.number_connected_components(undirected) if undirected.number_of_nodes() else 0
        density = round(float(nx.density(nx_graph)), 4) if nx_graph.number_of_nodes() > 1 else 0.0

        # Ensure safe_conflict_by_id is referenced so open inbox count reflects full namespace at known_at
        open_inbox_count = sum(
            1 for c in safe_conflict_by_id.values() if c.status in ("open", "proposed")
        )

        return {
            "namespace": ns.slug,
            "as_of": query_res.as_of.model_dump(),
            "epistemic_summary": query_res.epistemic_summary.model_dump(),
            "graph_stats": {
                "node_count": len(nodes),
                "edge_count": len(edges),
                "total_matched_claims": len(query_res.claims),
                "connected_components": comp_count,
                "density": density,
                "open_inbox_conflicts": open_inbox_count,
            },
            "nodes": nodes,
            "edges": edges,
            "claims": [c.model_dump() for c in query_res.claims],
            "conflicts": safe_conflicts_for_response,
            "sources": [s.model_dump() for s in query_res.sources],
        }

    @app.get("/api/entities/{entity_id}")
    async def inspect_entity(
        entity_id: str,
        namespace: Annotated[str, Query()] = default_namespace,
        valid_at: Annotated[str | None, Query()] = None,
        known_at: Annotated[str | None, Query()] = None,
        overlap_mode: Annotated[OverlapMode, Query()] = "plausible",
    ) -> dict[str, Any]:
        """Inspect a node: verbatim grounded claims, history, observations, and Living Wiki Markdown."""
        ns = engine.store.get_namespace(namespace)
        if ns is None:
            raise HTTPException(status_code=404, detail=f"Namespace not found: {namespace}")

        v_at = _clean_opt_str(valid_at)
        k_at = _clean_opt_str(known_at)

        compiler = WikiCompiler(engine.store)
        try:
            rendered = compiler.render_entity_markdown(
                namespace=namespace,
                entity_id=entity_id,
                known_at=k_at,
                wiki_dir=resolved_wiki_dir,
            )
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc

        ent = rendered["entity"]
        # Fetch claims valid at (valid_at, known_at) for this entity (outgoing + incoming)
        q_all = await engine.query_as_of(
            namespace=namespace,
            query="",
            valid_at=v_at,
            known_at=k_at,
            overlap_mode=overlap_mode,
            include_observations=False,
            limit=1000,
        )
        outgoing_claims = [c.model_dump() for c in q_all.claims if c.subject.entity_id == ent.id]
        incoming_claims = [
            c.model_dump()
            for c in q_all.claims
            if c.object.entity_id == ent.id and c.subject.entity_id != ent.id
        ]

        # Full chronological history (excluding tombstoned claims via store.get_entity_history)
        hist = engine.get_entity_history(
            namespace=namespace,
            entity_id_or_name=ent.id,
            known_at=k_at,
        )
        # Filter out any tombstoned history entries as INV-5 defense-in-depth
        safe_history: list[dict[str, Any]] = []
        for entry in hist.timeline:
            cur_ver = engine.store.get_current_claim_version(entry.claim_id)
            if cur_ver is not None and cur_ver.status == "tombstoned":
                continue
            safe_history.append(entry.model_dump())

        # Pending non-redacted observations for this entity
        snap = compiler._load_snapshot(namespace=namespace, known_at=k_at)
        entity_obs = [
            o.model_dump()
            for o in snap.observations
            if o.subject_entity_id == ent.id
            or o.subject_text.strip().lower() == ent.canonical_name.lower()
        ]

        return {
            "namespace": ns.slug,
            "as_of": q_all.as_of.model_dump(),
            "entity": ent.model_dump(),
            "slug": rendered["slug"],
            "rel_path": rendered["rel_path"],
            "aliases": rendered["aliases"],
            "has_human_notes": rendered["has_human_notes"],
            "markdown": rendered["markdown"],
            "outgoing_claims": outgoing_claims,
            "incoming_claims": incoming_claims,
            "history": safe_history,
            "observations": entity_obs,
        }

    @app.get("/api/claims/{claim_id}")
    async def trace_claim_endpoint(claim_id: str) -> dict[str, Any]:
        """Trace full provenance & version history for a claim (404 if tombstoned — INV-5)."""
        try:
            traced = engine.trace_claim(claim_id)
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        if traced.current_version.status == "tombstoned":
            raise HTTPException(status_code=404, detail=f"Claim not available: {claim_id}")
        return traced.model_dump()

    @app.get("/api/conflicts")
    async def list_conflicts_endpoint(
        namespace: str = Query(default=default_namespace),
        status: str = Query(default="all"),
        known_at: str | None = Query(default=None),
    ) -> dict[str, Any]:
        """Return Contradiction Inbox tickets enriched with contender claims, quotes, and authority."""
        ns = engine.store.get_namespace(namespace)
        if ns is None:
            raise HTTPException(status_code=404, detail=f"Namespace not found: {namespace}")

        allowed_statuses: set[ConflictStatus]
        if status == "all":
            allowed_statuses = {"open", "proposed", "resolved", "dismissed"}
        elif status == "actionable":
            allowed_statuses = {"open", "proposed"}
        elif status in ("open", "proposed", "resolved", "dismissed"):
            allowed_statuses = {status}  # type: ignore[assignment]
        else:
            raise HTTPException(
                status_code=400,
                detail="Invalid status filter. Use all, actionable, open, proposed, resolved, or dismissed.",
            )

        k_at = _clean_opt_str(known_at)
        compiler = WikiCompiler(engine.store)
        snap = compiler._load_snapshot(namespace=namespace, known_at=k_at)

        items: list[dict[str, Any]] = []
        counts = {"open": 0, "proposed": 0, "resolved": 0, "dismissed": 0}

        for sc in snap.conflicts:
            counts[sc.status] = counts.get(sc.status, 0) + 1
            if sc.status not in allowed_statuses:
                continue

            contenders: list[dict[str, Any]] = []
            for cid in sc.claim_ids:
                rec = snap.claims.get(cid)
                if rec is None:
                    continue
                subj_ent = snap.entities.get(rec.subject_entity_id) or engine.store.get_entity(
                    rec.subject_entity_id
                )
                obj_val = rec.claim.object_literal or ""
                if rec.object_entity_id is not None:
                    obj_ent = snap.entities.get(rec.object_entity_id) or engine.store.get_entity(
                        rec.object_entity_id
                    )
                    if obj_ent is not None:
                        obj_val = obj_ent.canonical_name

                ev_enriched: list[dict[str, Any]] = []
                max_authority = 0
                for ev in rec.effective_evidence:
                    weight = engine.store.get_authority_weight(
                        ns.id, rec.claim.domain_category, ev.source_type
                    )
                    max_authority = max(max_authority, weight)
                    ev_enriched.append(
                        {
                            **ev.model_dump(),
                            "authority_weight": weight,
                        }
                    )

                contenders.append(
                    {
                        "claim_id": rec.claim.id,
                        "kind": rec.claim.kind,
                        "subject": {
                            "entity_id": rec.subject_entity_id,
                            "canonical_name": subj_ent.canonical_name
                            if subj_ent is not None
                            else rec.subject_entity_id,
                        },
                        "predicate": rec.claim.predicate,
                        "object": {
                            "entity_id": rec.object_entity_id,
                            "value": obj_val,
                        },
                        "qualifiers": rec.claim.qualifiers,
                        "domain_category": rec.claim.domain_category,
                        "statement": rec.claim.statement,
                        "status": rec.version.status,
                        "confidence": rec.version.confidence,
                        "max_authority_weight": max_authority,
                        "temporal": {
                            "valid_from": rec.version.valid_from.to_view(),
                            "valid_until": rec.version.valid_until.to_view(),
                            "observed_at": rec.version.observed_at,
                            "system_from": rec.version.system_from,
                        },
                        "evidence": ev_enriched,
                    }
                )

            items.append(
                {
                    "conflict_id": sc.conflict_id,
                    "conflict_type": sc.conflict_type,
                    "status": sc.status,
                    "severity": sc.severity,
                    "summary": sc.summary,
                    "claim_ids": sc.claim_ids,
                    "opened_at": sc.opened_at,
                    "proposed_resolution": sc.proposed_resolution,
                    "proposed_by": sc.proposed_by,
                    "resolved_by": sc.resolved_by,
                    "resolution_note": sc.resolution_note,
                    "resolved_at": sc.resolved_at,
                    "contenders": contenders,
                }
            )

        # Sort actionable items first (open/proposed newest first), then resolved/dismissed
        status_rank = {"open": 0, "proposed": 1, "resolved": 2, "dismissed": 3}
        items.sort(key=lambda it: (status_rank.get(it["status"], 9), it["opened_at"]), reverse=False)
        return {
            "namespace": ns.slug,
            "counts": counts,
            "total": len(items),
            "conflicts": items,
        }

    @app.post("/api/conflicts/{conflict_id}/propose")
    async def propose_conflict_resolution(
        conflict_id: str,
        body: ProposeResolutionBody,
    ) -> dict[str, Any]:
        """Submit a non-destructive resolution proposal for a conflict."""
        async with write_lock:
            conflict = engine.store.get_conflict(conflict_id)
            if conflict is None:
                raise HTTPException(status_code=404, detail=f"Conflict not found: {conflict_id}")
            proposal = ResolutionProposal(
                action=body.action,
                winner_claim_id=body.winner_claim_id,
                rationale=body.rationale,
                proposed_by=body.proposed_by,
            )
            try:
                updated = engine.propose_resolution(conflict_id=conflict_id, proposal=proposal)
            except KeyError as exc:
                raise HTTPException(status_code=404, detail=str(exc)) from exc
            except ValueError as exc:
                raise HTTPException(status_code=400, detail=str(exc)) from exc

            ns_slug = _namespace_slug_by_id(engine, updated.namespace_id)
            wiki_export = _maybe_sync_wiki(ns_slug) if ns_slug else None
            return {
                "conflict": updated.model_dump(),
                "wiki_export": wiki_export,
            }

    @app.post("/api/conflicts/{conflict_id}/resolve")
    async def resolve_conflict_endpoint(
        conflict_id: str,
        body: ResolveConflictBody,
    ) -> dict[str, Any]:
        """Resolve a conflict in SQLite core and immediately refresh the Living Wiki (Phase 4 Exit #2)."""
        async with write_lock:
            conflict = engine.store.get_conflict(conflict_id)
            if conflict is None:
                raise HTTPException(status_code=404, detail=f"Conflict not found: {conflict_id}")
            try:
                res = engine.apply_resolution(
                    conflict_id=conflict_id,
                    action=body.action,
                    winner_claim_id=body.winner_claim_id,
                    resolved_by=body.resolved_by,
                    resolution_note=body.resolution_note,
                    actor_type="human",
                )
            except KeyError as exc:
                raise HTTPException(status_code=404, detail=str(exc)) from exc
            except ValueError as exc:
                raise HTTPException(status_code=400, detail=str(exc)) from exc

            ns_slug = _namespace_slug_by_id(engine, conflict.namespace_id)
            wiki_export = _maybe_sync_wiki(ns_slug) if ns_slug else None
            return {
                "resolution": res.model_dump(),
                "wiki_export": wiki_export,
            }

    @app.post("/api/wiki/export")
    async def trigger_wiki_export(body: WikiExportBody) -> dict[str, Any]:
        """Manually refresh the materialized Living Wiki projection on disk."""
        if resolved_wiki_dir is None:
            raise HTTPException(
                status_code=400,
                detail="Wiki export directory is not configured. Start with --wiki-dir to enable live sync.",
            )
        async with write_lock:
            try:
                res = engine.export_wiki(
                    namespace=body.namespace,
                    output_dir=resolved_wiki_dir,
                    incremental=body.incremental,
                    known_at=_clean_opt_str(body.known_at),
                )
            except KeyError as exc:
                raise HTTPException(status_code=404, detail=str(exc)) from exc
            return res.model_dump()

    @app.get("/api/query")
    async def query_as_of_endpoint(
        namespace: Annotated[str, Query()] = default_namespace,
        q: Annotated[str, Query()] = "",
        valid_at: Annotated[str | None, Query()] = None,
        known_at: Annotated[str | None, Query()] = None,
        overlap_mode: Annotated[OverlapMode, Query()] = "plausible",
        predicate: Annotated[str | None, Query()] = None,
        include_observations: Annotated[bool, Query()] = False,
        limit: Annotated[int, Query(ge=1, le=500)] = 50,
    ) -> dict[str, Any]:
        """Structured bi-temporal epistemic query endpoint."""
        res = await engine.query_as_of(
            namespace=namespace,
            query=q,
            valid_at=_clean_opt_str(valid_at),
            known_at=_clean_opt_str(known_at),
            overlap_mode=overlap_mode,
            predicate=_clean_opt_str(predicate),
            include_observations=include_observations,
            limit=limit,
        )
        return res.model_dump()

    return app
