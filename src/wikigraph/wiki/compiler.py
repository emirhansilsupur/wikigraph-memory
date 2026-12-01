"""Deterministic Living Wiki compiler (Materialized Markdown Projection from SQLite SoT).

Enforces:
- INV-1: Every rendered claim carries verbatim evidence footnotes (``[^ev_...]``).
- INV-2: Optional bi-temporal ``known_at`` snapshot projection.
- INV-3: Preserves fuzzy temporal intervals without inventing dates.
- INV-5: Zero redaction leaks (tombstoned claims, redacted spans, redacted-source
  observations, and tombstoned conflict summaries are excluded).
- INV-6: SQLite is the Single Source of Truth; deleting and rebuilding produces
  byte-for-byte identical Markdown output (excluding user human-notes).
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from wikigraph.core.models import (
    Claim,
    ClaimEvidenceView,
    ClaimVersion,
    Conflict,
    ConflictStatus,
    Entity,
    FuzzyTimeBound,
    Observation,
    WikiExportResult,
)
from wikigraph.core.store import MemoryStore
from wikigraph.core.temporal import normalize_timestamp
from wikigraph.wiki.human_notes import (
    extract_human_notes,
    has_custom_human_notes,
    render_human_notes_section,
)
from wikigraph.wiki.slugs import assign_entity_slugs

MANIFEST_FILENAME = ".wikigraph-manifest.json"
WIKI_SCHEMA_VERSION = 1


def _sha256(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _yaml_quote(value: str) -> str:
    return json.dumps(value, ensure_ascii=False)


def _escape_link_label(text: str) -> str:
    return text.replace("|", "\\|").replace("\n", " ").strip()


def _escape_table_cell(text: str) -> str:
    return text.replace("|", "\\|").replace("\n", " ").strip()


def _format_fuzzy_bound(bound: FuzzyTimeBound) -> str | None:
    if not bound.is_known:
        return None
    if bound.precision == "exact" and bound.normalized_start:
        return bound.normalized_start
    if bound.precision == "day" and bound.normalized_start:
        return bound.normalized_start[:10]
    if bound.raw_expression and bound.normalized_start and bound.normalized_end:
        return (
            f"{bound.raw_expression} "
            f"[{bound.normalized_start[:10]}..{bound.normalized_end[:10]})"
        )
    if bound.raw_expression:
        return bound.raw_expression
    return bound.normalized_start


def _format_temporal_badge(version: ClaimVersion) -> str:
    vf = _format_fuzzy_bound(version.valid_from)
    vu = _format_fuzzy_bound(version.valid_until)
    if vf and vu:
        return f"valid: {vf} → {vu}"
    if vf:
        return f"valid: {vf} → ongoing"
    if vu:
        return f"valid: unspecified → {vu}"
    if version.observed_at:
        return f"valid: unspecified, observed {version.observed_at[:10]}"
    return "valid: unspecified"


def _format_qualifiers(qualifiers: dict[str, str]) -> str:
    if not qualifiers:
        return ""
    pairs = ", ".join(f"{k}={v}" for k, v in sorted(qualifiers.items()))
    return f" (`{pairs}`)"


def _format_footnote_def(ev: ClaimEvidenceView) -> str:
    if ev.line_start is not None and ev.line_end is not None:
        loc = (
            f"line {ev.line_start}"
            if ev.line_start == ev.line_end
            else f"lines {ev.line_start}-{ev.line_end}"
        )
    else:
        loc = f"chars {ev.char_start}-{ev.char_end}"
    excerpt_lines = ev.excerpt.replace("\r\n", "\n").split("\n")
    if len(excerpt_lines) == 1:
        excerpt_md = excerpt_lines[0]
    else:
        excerpt_md = excerpt_lines[0] + "\n" + "\n".join(f"    {ln}" for ln in excerpt_lines[1:])
    return (
        f"[^{ev.evidence_span_id}]: `{ev.uri}` "
        f"(`{ev.source_type}`, {loc}, `{ev.source_version_id}`) — {excerpt_md}"
    )


def _claim_sort_key(record: _ClaimRecord) -> tuple[str, str, str]:
    anchor = (
        record.version.valid_from.normalized_start
        or record.version.observed_at
        or record.version.system_from
    )
    return (anchor, record.claim.predicate, record.claim.id)


@dataclass(slots=True)
class _ClaimRecord:
    claim: Claim
    version: ClaimVersion
    subject_entity_id: str
    object_entity_id: str | None
    direct_evidence: list[ClaimEvidenceView] = field(default_factory=list)
    effective_evidence: list[ClaimEvidenceView] = field(default_factory=list)
    derived_from_ids: list[str] = field(default_factory=list)
    superseded_by_ids: list[str] = field(default_factory=list)
    supersedes_ids: list[str] = field(default_factory=list)
    refines_ids: list[str] = field(default_factory=list)
    conflict_ids: list[str] = field(default_factory=list)


@dataclass(slots=True)
class _SafeConflict:
    conflict_id: str
    conflict_type: str
    status: ConflictStatus
    severity: str
    summary: str
    claim_ids: list[str]
    opened_at: str
    proposed_resolution: dict[str, Any] | None
    proposed_by: str | None
    resolved_by: str | None
    resolution_note: str | None
    resolved_at: str | None


@dataclass(slots=True)
class _WikiSnapshot:
    namespace_slug: str
    namespace_id: str
    known_at: str | None
    entities: dict[str, Entity]
    entity_aliases: dict[str, list[str]]
    entity_slugs: dict[str, str]
    claims: dict[str, _ClaimRecord]
    conflicts: list[_SafeConflict]
    observations: list[Observation]
    source_count: int


class WikiCompiler:
    """Compiles a deterministic Obsidian-compatible Living Wiki from SQLite SoT."""

    def __init__(self, store: MemoryStore) -> None:
        self.store = store

    def export(
        self,
        namespace: str,
        output_dir: str | Path,
        *,
        incremental: bool = True,
        known_at: str | None = None,
    ) -> WikiExportResult:
        """Materialize Markdown pages for ``namespace`` into ``output_dir``."""
        snapshot = self._load_snapshot(namespace=namespace, known_at=known_at)
        out_root = Path(output_dir)
        out_root.mkdir(parents=True, exist_ok=True)
        entities_dir = out_root / "entities"
        entities_dir.mkdir(parents=True, exist_ok=True)

        # Render deterministic generated bodies (excluding Human Notes) for all target pages
        target_bodies: dict[str, str] = {}
        for ent in self._sorted_entities(snapshot):
            slug = snapshot.entity_slugs[ent.id]
            rel_path = f"entities/{slug}.md"
            target_bodies[rel_path] = self._render_entity_page(snapshot, ent)

        target_bodies["timeline.md"] = self._render_timeline_page(snapshot)
        target_bodies["conflicts.md"] = self._render_conflicts_page(snapshot)
        target_bodies["index.md"] = self._render_index_page(snapshot)

        written_files: list[str] = []
        skipped_files: list[str] = []
        deleted_files: list[str] = []
        preserved_human_note_files: list[str] = []
        manifest_files: dict[str, dict[str, str]] = {}

        # Write / incrementally skip target pages while preserving Human Notes
        for rel_path in sorted(target_bodies):
            generated_body = target_bodies[rel_path]
            file_path = out_root / rel_path
            existing_disk: str | None = None
            existing_notes: str | None = None
            if file_path.exists():
                existing_disk = file_path.read_text(encoding="utf-8")
                existing_notes = extract_human_notes(existing_disk)
                if has_custom_human_notes(existing_disk):
                    preserved_human_note_files.append(rel_path)

            final_content = generated_body + "\n" + render_human_notes_section(existing_notes)
            gen_hash = _sha256(generated_body)
            content_hash = _sha256(final_content)
            manifest_files[rel_path] = {
                "generated_hash": gen_hash,
                "content_hash": content_hash,
            }

            if incremental and existing_disk is not None and existing_disk == final_content:
                skipped_files.append(rel_path)
            else:
                file_path.parent.mkdir(parents=True, exist_ok=True)
                file_path.write_text(final_content, encoding="utf-8")
                written_files.append(rel_path)

        # Prune or safely archive stale entity pages no longer in the live snapshot
        existing_entity_files = sorted(entities_dir.glob("*.md"))
        for stale_path in existing_entity_files:
            rel_path = f"entities/{stale_path.name}"
            if rel_path in target_bodies:
                continue
            existing_disk = stale_path.read_text(encoding="utf-8")
            if has_custom_human_notes(existing_disk):
                # Never lose user notes, while scrubbing all generated claim/source content (INV-5)
                notes = extract_human_notes(existing_disk)
                archived_body = self._render_archived_entity_stub(
                    namespace_slug=snapshot.namespace_slug,
                    slug=stale_path.stem,
                )
                final_content = archived_body + "\n" + render_human_notes_section(notes)
                manifest_files[rel_path] = {
                    "generated_hash": _sha256(archived_body),
                    "content_hash": _sha256(final_content),
                }
                preserved_human_note_files.append(rel_path)
                if incremental and existing_disk == final_content:
                    skipped_files.append(rel_path)
                else:
                    stale_path.write_text(final_content, encoding="utf-8")
                    written_files.append(rel_path)
            else:
                stale_path.unlink()
                deleted_files.append(rel_path)

        # Write deterministic manifest (no wall-clock timestamps -> byte-for-byte deterministic)
        manifest_payload = {
            "schema_version": WIKI_SCHEMA_VERSION,
            "namespace": snapshot.namespace_slug,
            "known_at": snapshot.known_at,
            "files": dict(sorted(manifest_files.items())),
        }
        manifest_text = json.dumps(manifest_payload, indent=2, sort_keys=True, ensure_ascii=False) + "\n"
        manifest_path = out_root / MANIFEST_FILENAME
        existing_manifest = (
            manifest_path.read_text(encoding="utf-8") if manifest_path.exists() else None
        )
        if not incremental or existing_manifest != manifest_text:
            manifest_path.write_text(manifest_text, encoding="utf-8")

        return WikiExportResult(
            namespace=snapshot.namespace_slug,
            output_dir=str(out_root),
            known_at=snapshot.known_at,
            incremental=incremental,
            entity_count=len(snapshot.entities),
            claim_count=len(snapshot.claims),
            conflict_count=len(snapshot.conflicts),
            written_files=sorted(written_files),
            skipped_files=sorted(skipped_files),
            deleted_files=sorted(deleted_files),
            preserved_human_note_files=sorted(set(preserved_human_note_files)),
        )

    def render_entity_markdown(
        self,
        namespace: str,
        entity_id: str,
        *,
        known_at: str | None = None,
        wiki_dir: str | Path | None = None,
    ) -> dict[str, Any]:
        """Render deterministic Living Wiki Markdown for a single visible entity (INV-1/2/5/6)."""
        snapshot = self._load_snapshot(namespace=namespace, known_at=known_at)
        ent = snapshot.entities.get(entity_id)
        if ent is None:
            raise KeyError(f"Entity not visible in namespace '{namespace}': {entity_id}")
        slug = snapshot.entity_slugs[ent.id]
        rel_path = f"entities/{slug}.md"
        generated_body = self._render_entity_page(snapshot, ent)

        existing_notes: str | None = None
        custom_notes = False
        if wiki_dir is not None:
            disk_path = Path(wiki_dir) / rel_path
            if disk_path.exists():
                disk_text = disk_path.read_text(encoding="utf-8")
                existing_notes = extract_human_notes(disk_text)
                custom_notes = has_custom_human_notes(disk_text)

        full_markdown = generated_body + "\n" + render_human_notes_section(existing_notes)
        return {
            "entity": ent,
            "slug": slug,
            "rel_path": rel_path,
            "aliases": snapshot.entity_aliases.get(ent.id, [ent.canonical_name]),
            "markdown": full_markdown,
            "has_human_notes": custom_notes,
            "known_at": snapshot.known_at,
        }

    # ------------------------------------------------------------------
    # Snapshot Loading (Strictly from SQLite SoT, Enforcing INV-1/2/5/6)
    # ------------------------------------------------------------------

    def _load_snapshot(self, namespace: str, known_at: str | None) -> _WikiSnapshot:
        ns = self.store.get_namespace(namespace)
        if ns is None:
            raise KeyError(f"Namespace not found: {namespace}")
        known_ts = normalize_timestamp(known_at) if known_at is not None else None

        # 1. Load entities and resolve merged ID chains
        all_ent_rows = self.store.conn.execute(
            "SELECT * FROM entities WHERE namespace_id = ? ORDER BY id ASC",
            (ns.id,),
        ).fetchall()
        raw_entities: dict[str, Entity] = {
            str(r["id"]): self.store._row_to_entity(r) for r in all_ent_rows
        }

        def resolve_canonical_id(eid: str) -> str:
            visited: set[str] = set()
            curr = eid
            while curr in raw_entities and curr not in visited:
                visited.add(curr)
                nxt = raw_entities[curr].merged_into_entity_id
                if nxt is None:
                    return curr
                curr = nxt
            return curr

        live_entities: dict[str, Entity] = {
            e.id: e for e in raw_entities.values() if e.merged_into_entity_id is None
        }

        # 2. Identify all currently tombstoned claims across the namespace (INV-5 guard)
        tomb_rows = self.store.conn.execute(
            """
            SELECT c.id, c.subject_entity_id, c.object_entity_id
            FROM claims c
            JOIN claim_versions cv ON cv.claim_id = c.id AND cv.system_until IS NULL
            WHERE c.namespace_id = ? AND cv.status = 'tombstoned'
            """,
            (ns.id,),
        ).fetchall()
        tombstoned_claim_ids: set[str] = set()
        tombstoned_entity_ids: set[str] = set()
        for r in tomb_rows:
            tombstoned_claim_ids.add(str(r["id"]))
            tombstoned_entity_ids.add(resolve_canonical_id(str(r["subject_entity_id"])))
            if r["object_entity_id"] is not None:
                tombstoned_entity_ids.add(resolve_canonical_id(str(r["object_entity_id"])))

        # 3. Load claims at target transaction time (current or explicit known_at)
        if known_ts is None:
            claim_rows = self.store.conn.execute(
                """
                SELECT c.*, cv.id AS cv_id, cv.version_no AS cv_version_no,
                       cv.status AS cv_status, cv.confidence AS cv_confidence,
                       cv.valid_from_raw, cv.valid_from_start, cv.valid_from_end, cv.valid_from_precision,
                       cv.valid_until_raw, cv.valid_until_start, cv.valid_until_end, cv.valid_until_precision,
                       cv.observed_at, cv.system_from, cv.system_until, cv.change_event_id
                FROM claims c
                JOIN claim_versions cv ON cv.claim_id = c.id AND cv.system_until IS NULL
                WHERE c.namespace_id = ? AND cv.status <> 'tombstoned'
                ORDER BY c.id ASC
                """,
                (ns.id,),
            ).fetchall()
        else:
            claim_rows = self.store.conn.execute(
                """
                SELECT c.*, cv.id AS cv_id, cv.version_no AS cv_version_no,
                       cv.status AS cv_status, cv.confidence AS cv_confidence,
                       cv.valid_from_raw, cv.valid_from_start, cv.valid_from_end, cv.valid_from_precision,
                       cv.valid_until_raw, cv.valid_until_start, cv.valid_until_end, cv.valid_until_precision,
                       cv.observed_at, cv.system_from, cv.system_until, cv.change_event_id
                FROM claims c
                JOIN claim_versions cv ON cv.claim_id = c.id
                WHERE c.namespace_id = ?
                  AND cv.system_from <= ?
                  AND (cv.system_until IS NULL OR cv.system_until > ?)
                  AND cv.status <> 'tombstoned'
                ORDER BY c.id ASC
                """,
                (ns.id, known_ts, known_ts),
            ).fetchall()

        claims: dict[str, _ClaimRecord] = {}
        active_entity_ids: set[str] = set()
        live_source_ids: set[str] = set()

        for r in claim_rows:
            claim = self.store._row_to_claim(r)
            if claim.id in tombstoned_claim_ids:
                continue
            version = self.store._joined_row_to_version(r)
            subj_id = resolve_canonical_id(claim.subject_entity_id)
            obj_id = (
                resolve_canonical_id(claim.object_entity_id)
                if claim.object_entity_id is not None
                else None
            )
            ev_views = self.store._load_claim_evidence_views(claim.id, include_redacted=False)
            ev_views.sort(
                key=lambda e: (e.source_id, e.source_version_id, e.char_start, e.evidence_span_id)
            )
            # INV-5 defense-in-depth: never render a direct claim with zero live non-redacted evidence
            if claim.kind == "direct" and not ev_views:
                continue

            for ev in ev_views:
                live_source_ids.add(ev.source_id)

            claims[claim.id] = _ClaimRecord(
                claim=claim,
                version=version,
                subject_entity_id=subj_id,
                object_entity_id=obj_id,
                direct_evidence=ev_views,
            )
            active_entity_ids.add(subj_id)
            if obj_id is not None:
                active_entity_ids.add(obj_id)

        # 4. Load claim relations (filtered to surviving claims & known_at)
        rel_sql = "SELECT * FROM claim_relations WHERE namespace_id = ?"
        rel_params: list[Any] = [ns.id]
        if known_ts is not None:
            rel_sql += " AND recorded_at <= ?"
            rel_params.append(known_ts)
        rel_sql += " ORDER BY recorded_at ASC, id ASC"
        for rr in self.store.conn.execute(rel_sql, rel_params).fetchall():
            src_cid = str(rr["from_claim_id"])
            dst_cid = str(rr["to_claim_id"])
            rtype = str(rr["relation_type"])
            if src_cid not in claims or dst_cid not in claims:
                continue
            if rtype == "DERIVED_FROM" and dst_cid not in claims[src_cid].derived_from_ids:
                claims[src_cid].derived_from_ids.append(dst_cid)
            elif rtype == "SUPERSEDES":
                if dst_cid not in claims[src_cid].supersedes_ids:
                    claims[src_cid].supersedes_ids.append(dst_cid)
                if src_cid not in claims[dst_cid].superseded_by_ids:
                    claims[dst_cid].superseded_by_ids.append(src_cid)
            elif rtype == "REFINES" and dst_cid not in claims[src_cid].refines_ids:
                claims[src_cid].refines_ids.append(dst_cid)

        for rec in claims.values():
            rec.derived_from_ids.sort()
            rec.supersedes_ids.sort()
            rec.superseded_by_ids.sort()
            rec.refines_ids.sort()

        # Resolve transitive evidence spans for inferred claims (INV-1 full traceability)
        def collect_evidence(cid: str, visited: set[str]) -> list[ClaimEvidenceView]:
            if cid in visited or cid not in claims:
                return []
            visited.add(cid)
            rec = claims[cid]
            collected: dict[str, ClaimEvidenceView] = {
                e.evidence_span_id: e for e in rec.direct_evidence
            }
            if rec.claim.kind == "inferred":
                for parent_id in rec.derived_from_ids:
                    for pev in collect_evidence(parent_id, visited):
                        collected[pev.evidence_span_id] = pev
            return sorted(
                collected.values(),
                key=lambda e: (e.source_id, e.source_version_id, e.char_start, e.evidence_span_id),
            )

        for cid, rec in claims.items():
            rec.effective_evidence = collect_evidence(cid, set())

        # 5. Load conflicts with INV-5 tombstone leak protection & INV-2 known_at handling
        cnf_sql = "SELECT * FROM conflicts WHERE namespace_id = ?"
        cnf_params: list[Any] = [ns.id]
        if known_ts is not None:
            cnf_sql += " AND opened_at <= ?"
            cnf_params.append(known_ts)
        cnf_sql += " ORDER BY opened_at ASC, id ASC"

        safe_conflicts: list[_SafeConflict] = []
        for cr in self.store.conn.execute(cnf_sql, cnf_params).fetchall():
            conflict = self.store.get_conflict(str(cr["id"]))
            if conflict is None:
                continue
            safe = self._sanitize_conflict(
                conflict=conflict,
                live_claims=claims,
                tombstoned_claim_ids=tombstoned_claim_ids,
                known_ts=known_ts,
            )
            if safe is None:
                continue
            safe_conflicts.append(safe)
            if safe.status in ("open", "proposed"):
                for cid in safe.claim_ids:
                    if cid in claims and safe.conflict_id not in claims[cid].conflict_ids:
                        claims[cid].conflict_ids.append(safe.conflict_id)

        # 6. Load pending observations excluding those originating from redacted sources (INV-5)
        obs_sql = """
            SELECT o.*
            FROM observations o
            LEFT JOIN source_versions sv ON sv.id = o.source_version_id
            WHERE o.namespace_id = ?
              AND o.status = 'pending'
              AND (o.source_version_id IS NULL OR sv.is_redacted = 0)
        """
        obs_params: list[Any] = [ns.id]
        if known_ts is not None:
            obs_sql += " AND o.recorded_at <= ?"
            obs_params.append(known_ts)
        obs_sql += " ORDER BY o.recorded_at ASC, o.id ASC"
        observations: list[Observation] = [
            self.store._row_to_observation(r)
            for r in self.store.conn.execute(obs_sql, obs_params).fetchall()
        ]
        obs_entity_ids: set[str] = set()
        for obs in observations:
            if obs.subject_entity_id is not None:
                obs_entity_ids.add(resolve_canonical_id(obs.subject_entity_id))

        # 7. Filter entities: omit entities whose ONLY presence came from tombstoned/redacted data
        # or (for historical snapshots) entities created strictly after known_ts.
        redacted_only_entities = self._find_redacted_only_entities(ns.id)
        visible_entities: dict[str, Entity] = {}
        for eid, ent in live_entities.items():
            has_live_refs = eid in active_entity_ids or eid in obs_entity_ids
            if not has_live_refs and (eid in tombstoned_entity_ids or eid in redacted_only_entities):
                continue
            if known_ts is not None and not has_live_refs and ent.created_at > known_ts:
                continue
            visible_entities[eid] = ent

        # 8. Load live (non-redacted-source) aliases for visible entities
        entity_aliases: dict[str, list[str]] = {}
        for eid in visible_entities:
            alias_sql = """
                SELECT DISTINCT ea.alias
                FROM entity_aliases ea
                LEFT JOIN source_versions sv ON sv.id = ea.source_version_id
                WHERE ea.entity_id = ?
                  AND (ea.source_version_id IS NULL OR sv.is_redacted = 0)
            """
            alias_params: list[Any] = [eid]
            if known_ts is not None:
                alias_sql += " AND (ea.source_version_id IS NULL OR sv.recorded_at <= ?)"
                alias_params.append(known_ts)
            alias_sql += " ORDER BY LOWER(ea.alias) ASC, ea.alias ASC"
            alias_rows = self.store.conn.execute(alias_sql, alias_params).fetchall()
            aliases = [str(r["alias"]) for r in alias_rows]
            if visible_entities[eid].canonical_name not in aliases:
                aliases.insert(0, visible_entities[eid].canonical_name)
            entity_aliases[eid] = aliases

        slugs = assign_entity_slugs(visible_entities.values())

        # Count non-redacted sources in namespace (respecting known_at)
        src_sql = """
            SELECT COUNT(DISTINCT s.id) AS cnt
            FROM sources s
            JOIN source_versions sv ON sv.source_id = s.id
            WHERE s.namespace_id = ? AND sv.is_redacted = 0
        """
        src_params: list[Any] = [ns.id]
        if known_ts is not None:
            src_sql += " AND sv.recorded_at <= ?"
            src_params.append(known_ts)
        src_row = self.store.conn.execute(src_sql, src_params).fetchone()
        source_count = max(len(live_source_ids), int(src_row["cnt"]) if src_row else 0)

        return _WikiSnapshot(
            namespace_slug=ns.slug,
            namespace_id=ns.id,
            known_at=known_ts,
            entities=visible_entities,
            entity_aliases=entity_aliases,
            entity_slugs=slugs,
            claims=claims,
            conflicts=safe_conflicts,
            observations=observations,
            source_count=source_count,
        )

    def _find_redacted_only_entities(self, namespace_id: str) -> set[str]:
        """Return entity IDs whose alias rows exist exclusively from redacted source versions."""
        rows = self.store.conn.execute(
            """
            SELECT ea.entity_id,
                   SUM(CASE WHEN ea.source_version_id IS NOT NULL AND sv.is_redacted = 1 THEN 1 ELSE 0 END) AS redacted_cnt,
                   SUM(CASE WHEN ea.source_version_id IS NULL OR sv.is_redacted = 0 THEN 1 ELSE 0 END) AS live_cnt
            FROM entity_aliases ea
            LEFT JOIN source_versions sv ON sv.id = ea.source_version_id
            WHERE ea.namespace_id = ?
            GROUP BY ea.entity_id
            """,
            (namespace_id,),
        ).fetchall()
        return {
            str(r["entity_id"])
            for r in rows
            if int(r["redacted_cnt"]) > 0 and int(r["live_cnt"]) == 0
        }

    @staticmethod
    def _sanitize_conflict(
        conflict: Conflict,
        live_claims: dict[str, _ClaimRecord],
        tombstoned_claim_ids: set[str],
        known_ts: str | None,
    ) -> _SafeConflict | None:
        touches_tombstone = any(cid in tombstoned_claim_ids for cid in conflict.claim_ids)
        live_cids = [cid for cid in conflict.claim_ids if cid in live_claims]

        eff_status: ConflictStatus = conflict.status
        resolved_by = conflict.resolved_by
        resolution_note = conflict.resolution_note
        resolved_at = conflict.resolved_at
        if known_ts is not None and resolved_at is not None and resolved_at > known_ts:
            eff_status = "proposed" if conflict.proposed_resolution else "open"
            resolved_by = None
            resolution_note = None
            resolved_at = None

        if touches_tombstone:
            # Never expose conflict summaries or proposals that may quote tombstoned claims (INV-5)
            min_required = 2 if eff_status in ("open", "proposed") else 1
            if len(live_cids) < min_required:
                return None
            return _SafeConflict(
                conflict_id=conflict.id,
                conflict_type=conflict.conflict_type,
                status=eff_status,
                severity=conflict.severity,
                summary=f"{conflict.conflict_type} across {len(live_cids)} claims.",
                claim_ids=live_cids,
                opened_at=conflict.opened_at,
                proposed_resolution=None,
                proposed_by=None,
                resolved_by=resolved_by,
                resolution_note=None,
                resolved_at=resolved_at,
            )

        if not live_cids:
            return None

        return _SafeConflict(
            conflict_id=conflict.id,
            conflict_type=conflict.conflict_type,
            status=eff_status,
            severity=conflict.severity,
            summary=conflict.summary,
            claim_ids=live_cids,
            opened_at=conflict.opened_at,
            proposed_resolution=conflict.proposed_resolution,
            proposed_by=conflict.proposed_by,
            resolved_by=resolved_by,
            resolution_note=resolution_note,
            resolved_at=resolved_at,
        )

    # ------------------------------------------------------------------
    # Deterministic Page Renderers
    # ------------------------------------------------------------------

    @staticmethod
    def _sorted_entities(snapshot: _WikiSnapshot) -> list[Entity]:
        return sorted(
            snapshot.entities.values(),
            key=lambda e: (e.canonical_name.lower(), e.id),
        )

    @staticmethod
    def _entity_link(snapshot: _WikiSnapshot, entity_id: str) -> str:
        ent = snapshot.entities.get(entity_id)
        slug = snapshot.entity_slugs.get(entity_id)
        if ent is None or slug is None:
            return f"`{entity_id}`"
        return f"[[entities/{slug}|{_escape_link_label(ent.canonical_name)}]]"

    def _object_display(self, snapshot: _WikiSnapshot, rec: _ClaimRecord) -> str:
        if rec.object_entity_id is not None and rec.object_entity_id in snapshot.entities:
            return self._entity_link(snapshot, rec.object_entity_id)
        literal = rec.claim.object_literal or ""
        return f"`{literal}`"

    def _render_claim_bullet(
        self,
        snapshot: _WikiSnapshot,
        rec: _ClaimRecord,
        footnotes: dict[str, ClaimEvidenceView],
        *,
        include_subject: bool = False,
        strikethrough: bool = False,
        prefix_label: str | None = None,
    ) -> str:
        obj_md = self._object_display(snapshot, rec)
        qual_md = _format_qualifiers(rec.claim.qualifiers)

        cite_tags: list[str] = []
        for ev in rec.effective_evidence:
            footnotes[ev.evidence_span_id] = ev
            cite_tags.append(f"[^{ev.evidence_span_id}]")
        cites_md = (" " + " ".join(cite_tags)) if cite_tags else ""

        meta_parts: list[str] = []
        if rec.claim.kind == "inferred":
            if rec.derived_from_ids:
                parents = ", ".join(f"`{pid}`" for pid in rec.derived_from_ids)
                meta_parts.append(f"inferred from {parents}")
            else:
                meta_parts.append("inferred")
        if rec.version.status != "active":
            if rec.version.status == "superseded" and rec.superseded_by_ids:
                by_str = ", ".join(f"`{cid}`" for cid in rec.superseded_by_ids)
                meta_parts.append(f"status: superseded by {by_str}")
            else:
                meta_parts.append(f"status: {rec.version.status}")
        if rec.supersedes_ids:
            sup_str = ", ".join(f"`{cid}`" for cid in rec.supersedes_ids)
            meta_parts.append(f"supersedes {sup_str}")
        meta_parts.append(_format_temporal_badge(rec.version))
        meta_parts.append(f"confidence: {rec.version.confidence:.2f}")
        if rec.conflict_ids:
            cnf_str = ", ".join(f"`{cid}`" for cid in sorted(rec.conflict_ids))
            meta_parts.append(f"conflict: {cnf_str}")
        meta_parts.append(f"claim: `{rec.claim.id}`")

        core_parts: list[str] = []
        if prefix_label:
            core_parts.append(f"**{prefix_label}** ·")
        if include_subject:
            core_parts.append(self._entity_link(snapshot, rec.subject_entity_id))
        core_parts.append(f"**`{rec.claim.predicate}`** → {obj_md}{qual_md} — {rec.claim.statement}")
        core = " ".join(core_parts)

        if strikethrough:
            core = f"~~{core}~~"
        meta = " · ".join(meta_parts)
        return f"- {core} *({meta})*{cites_md}"

    @staticmethod
    def _render_footnotes_section(footnotes: dict[str, ClaimEvidenceView]) -> list[str]:
        if not footnotes:
            return []
        lines = ["## Sources & Evidence", ""]
        for span_id in sorted(footnotes):
            lines.append(_format_footnote_def(footnotes[span_id]))
        lines.append("")
        return lines

    def _render_entity_page(self, snapshot: _WikiSnapshot, entity: Entity) -> str:
        aliases = snapshot.entity_aliases.get(entity.id, [entity.canonical_name])
        outgoing = [r for r in snapshot.claims.values() if r.subject_entity_id == entity.id]
        incoming = [
            r
            for r in snapshot.claims.values()
            if r.object_entity_id == entity.id and r.subject_entity_id != entity.id
        ]

        active_claims = sorted(
            (r for r in outgoing if r.version.status == "active"),
            key=_claim_sort_key,
        )
        disputed_claims = sorted(
            (r for r in outgoing if r.version.status == "disputed"),
            key=_claim_sort_key,
        )
        historical_claims = sorted(
            (r for r in outgoing if r.version.status in ("superseded", "retracted")),
            key=_claim_sort_key,
        )
        incoming_sorted = sorted(incoming, key=_claim_sort_key)

        entity_obs = [
            o
            for o in snapshot.observations
            if o.subject_entity_id == entity.id
            or o.subject_text.strip().lower() == entity.canonical_name.lower()
        ]

        footnotes: dict[str, ClaimEvidenceView] = {}
        lines: list[str] = [
            "---",
            f"entity_id: {_yaml_quote(entity.id)}",
            f"canonical_name: {_yaml_quote(entity.canonical_name)}",
            f"entity_type: {_yaml_quote(entity.entity_type)}",
            f"namespace: {_yaml_quote(snapshot.namespace_slug)}",
            "aliases:",
            *[f"  - {_yaml_quote(a)}" for a in aliases],
            f"generated_by: {_yaml_quote('wikigraph')}",
        ]
        if snapshot.known_at is not None:
            lines.append(f"known_at: {_yaml_quote(snapshot.known_at)}")
        lines.extend(
            [
                "---",
                "",
                f"# {entity.canonical_name}",
                "",
                (
                    f"> Type: `{entity.entity_type}` · Namespace: `{snapshot.namespace_slug}` · "
                    "Navigation: [[index|Index]] · [[timeline|Timeline]] · [[conflicts|Conflicts]]"
                ),
                "",
            ]
        )

        if entity.description:
            lines.extend([entity.description, ""])

        other_aliases = [a for a in aliases if a != entity.canonical_name]
        if other_aliases:
            alias_md = ", ".join(f"`{a}`" for a in other_aliases)
            lines.extend([f"**Aliases:** {alias_md}", ""])

        lines.extend(["## Active Claims", ""])
        if active_claims:
            for rec in active_claims:
                lines.append(self._render_claim_bullet(snapshot, rec, footnotes))
        else:
            lines.append("*No active claims recorded.*")
        lines.append("")

        if disputed_claims:
            lines.extend(
                [
                    "## Disputed Claims",
                    "",
                    "> [!warning] Open Conflicts",
                    "> This entity has disputed claims awaiting resolution. Review [[conflicts|Conflicts]].",
                    "",
                ]
            )
            for rec in disputed_claims:
                lines.append(self._render_claim_bullet(snapshot, rec, footnotes))
            lines.append("")

        if historical_claims:
            lines.extend(["## Historical Claims", ""])
            for rec in historical_claims:
                lines.append(
                    self._render_claim_bullet(snapshot, rec, footnotes, strikethrough=True)
                )
            lines.append("")

        if incoming_sorted:
            lines.extend(["## Incoming References", ""])
            for rec in incoming_sorted:
                subj_link = self._entity_link(snapshot, rec.subject_entity_id)
                qual_md = _format_qualifiers(rec.claim.qualifiers)
                cite_tags: list[str] = []
                for ev in rec.effective_evidence:
                    footnotes[ev.evidence_span_id] = ev
                    cite_tags.append(f"[^{ev.evidence_span_id}]")
                cites_md = (" " + " ".join(cite_tags)) if cite_tags else ""
                meta = (
                    f"status: {rec.version.status} · "
                    f"{_format_temporal_badge(rec.version)} · "
                    f"claim: `{rec.claim.id}`"
                )
                lines.append(
                    f"- {subj_link} **`{rec.claim.predicate}`** → **{entity.canonical_name}**"
                    f"{qual_md} — {rec.claim.statement} *({meta})*{cites_md}"
                )
            lines.append("")

        if entity_obs:
            lines.extend(["## Pending Observations", ""])
            for obs in entity_obs:
                qual_md = _format_qualifiers(obs.qualifiers)
                agent_part = f" · writer: `{obs.writer_agent_id}`" if obs.writer_agent_id else ""
                lines.append(
                    f"- *(unverified)* **`{obs.predicate}`** → `{obs.object_text}`{qual_md} "
                    f"— {obs.statement} *(confidence: {obs.confidence:.2f} · "
                    f"recorded: {obs.recorded_at[:10]}{agent_part} · id: `{obs.id}`)*"
                )
            lines.append("")

        lines.extend(self._render_footnotes_section(footnotes))
        return "\n".join(lines).rstrip("\n") + "\n"

    def _render_timeline_page(self, snapshot: _WikiSnapshot) -> str:
        footnotes: dict[str, ClaimEvidenceView] = {}
        dated: list[_ClaimRecord] = []
        undated: list[_ClaimRecord] = []
        for rec in snapshot.claims.values():
            if rec.version.valid_from.is_known and rec.version.valid_from.normalized_start:
                dated.append(rec)
            else:
                undated.append(rec)

        dated.sort(
            key=lambda r: (
                r.version.valid_from.normalized_start or "",
                snapshot.entities.get(r.subject_entity_id).canonical_name.lower()
                if r.subject_entity_id in snapshot.entities
                else r.subject_entity_id,
                r.claim.predicate,
                r.claim.id,
            )
        )
        undated.sort(
            key=lambda r: (
                r.version.observed_at or r.version.system_from,
                snapshot.entities.get(r.subject_entity_id).canonical_name.lower()
                if r.subject_entity_id in snapshot.entities
                else r.subject_entity_id,
                r.claim.predicate,
                r.claim.id,
            )
        )

        lines: list[str] = [
            "---",
            f"title: {_yaml_quote('Timeline')}",
            f"namespace: {_yaml_quote(snapshot.namespace_slug)}",
            f"generated_by: {_yaml_quote('wikigraph')}",
        ]
        if snapshot.known_at is not None:
            lines.append(f"known_at: {_yaml_quote(snapshot.known_at)}")
        lines.extend(
            [
                "---",
                "",
                f"# Timeline — {snapshot.namespace_slug}",
                "",
                "> Navigation: [[index|Index]] · [[conflicts|Conflicts]]",
                "",
                (
                    "Chronological evolution of grounded claims grouped by valid time. "
                    "Claims without an explicit valid date are listed separately under "
                    "*Observed (Valid Time Unspecified)* without inventing dates."
                ),
                "",
            ]
        )

        if not dated and not undated:
            lines.extend(["*No grounded claims recorded in this namespace.*", ""])
        else:
            current_month: str | None = None
            for rec in dated:
                start_iso = rec.version.valid_from.normalized_start or ""
                month_key = start_iso[:7]
                if month_key != current_month:
                    if current_month is not None:
                        lines.append("")
                    lines.extend([f"## {month_key}", ""])
                    current_month = month_key
                date_label = _format_fuzzy_bound(rec.version.valid_from) or start_iso[:10]
                lines.append(
                    self._render_claim_bullet(
                        snapshot,
                        rec,
                        footnotes,
                        include_subject=True,
                        strikethrough=rec.version.status in ("superseded", "retracted"),
                        prefix_label=date_label,
                    )
                )
            if current_month is not None:
                lines.append("")

            if undated:
                lines.extend(["## Observed (Valid Time Unspecified)", ""])
                for rec in undated:
                    obs_label = (
                        f"observed {(rec.version.observed_at or rec.version.system_from)[:10]}"
                    )
                    lines.append(
                        self._render_claim_bullet(
                            snapshot,
                            rec,
                            footnotes,
                            include_subject=True,
                            strikethrough=rec.version.status in ("superseded", "retracted"),
                            prefix_label=obs_label,
                        )
                    )
                lines.append("")

        lines.extend(self._render_footnotes_section(footnotes))
        return "\n".join(lines).rstrip("\n") + "\n"

    def _render_conflicts_page(self, snapshot: _WikiSnapshot) -> str:
        footnotes: dict[str, ClaimEvidenceView] = {}
        open_conflicts = [c for c in snapshot.conflicts if c.status in ("open", "proposed")]
        closed_conflicts = [c for c in snapshot.conflicts if c.status in ("resolved", "dismissed")]

        lines: list[str] = [
            "---",
            f"title: {_yaml_quote('Conflicts')}",
            f"namespace: {_yaml_quote(snapshot.namespace_slug)}",
            f"generated_by: {_yaml_quote('wikigraph')}",
        ]
        if snapshot.known_at is not None:
            lines.append(f"known_at: {_yaml_quote(snapshot.known_at)}")
        lines.extend(
            [
                "---",
                "",
                f"# Conflicts — {snapshot.namespace_slug}",
                "",
                "> Navigation: [[index|Index]] · [[timeline|Timeline]]",
                "",
                "## Open & Proposed Conflicts",
                "",
            ]
        )

        if not open_conflicts:
            lines.extend(["*No open or proposed conflicts.*", ""])
        else:
            for cnf in open_conflicts:
                lines.extend(self._render_conflict_block(snapshot, cnf, footnotes))

        lines.extend(["## Resolved & Dismissed Conflicts", ""])
        if not closed_conflicts:
            lines.extend(["*No resolved or dismissed conflicts.*", ""])
        else:
            for cnf in closed_conflicts:
                lines.extend(self._render_conflict_block(snapshot, cnf, footnotes))

        lines.extend(self._render_footnotes_section(footnotes))
        return "\n".join(lines).rstrip("\n") + "\n"

    def _render_conflict_block(
        self,
        snapshot: _WikiSnapshot,
        cnf: _SafeConflict,
        footnotes: dict[str, ClaimEvidenceView],
    ) -> list[str]:
        lines: list[str] = [
            f"### `{cnf.conflict_id}` — `{cnf.conflict_type}` (`{cnf.severity}`, status: `{cnf.status}`)",
            "",
            f"- **Summary:** {cnf.summary}",
            f"- **Opened:** `{cnf.opened_at}`",
        ]
        if cnf.proposed_resolution is not None:
            action = cnf.proposed_resolution.get("action", "")
            winner = cnf.proposed_resolution.get("winner_claim_id")
            rationale = cnf.proposed_resolution.get("rationale", "")
            winner_part = f", winner: `{winner}`" if winner else ""
            by_part = f" by `{cnf.proposed_by}`" if cnf.proposed_by else ""
            rat_part = f" — {rationale}" if rationale else ""
            lines.append(
                f"- **Proposed Resolution:** `{action}`{winner_part}{by_part}{rat_part}"
            )
        if cnf.status in ("resolved", "dismissed"):
            by_part = f"`{cnf.resolved_by}`" if cnf.resolved_by else "`unknown`"
            at_part = f" at `{cnf.resolved_at}`" if cnf.resolved_at else ""
            note_part = f" — {cnf.resolution_note}" if cnf.resolution_note else ""
            lines.append(f"- **Resolution:** `{cnf.status}` by {by_part}{at_part}{note_part}")

        lines.append("- **Contending Claims:**")
        for cid in sorted(cnf.claim_ids):
            rec = snapshot.claims.get(cid)
            if rec is None:
                continue
            bullet = self._render_claim_bullet(
                snapshot,
                rec,
                footnotes,
                include_subject=True,
                strikethrough=rec.version.status in ("superseded", "retracted"),
            )
            lines.append("  " + bullet)
        lines.append("")
        return lines

    def _render_index_page(self, snapshot: _WikiSnapshot) -> str:
        active_cnt = sum(1 for r in snapshot.claims.values() if r.version.status == "active")
        disputed_cnt = sum(1 for r in snapshot.claims.values() if r.version.status == "disputed")
        historical_cnt = sum(
            1 for r in snapshot.claims.values() if r.version.status in ("superseded", "retracted")
        )
        open_conflicts_cnt = sum(
            1 for c in snapshot.conflicts if c.status in ("open", "proposed")
        )

        lines: list[str] = [
            "---",
            f"title: {_yaml_quote('WikiGraph Index')}",
            f"namespace: {_yaml_quote(snapshot.namespace_slug)}",
            f"generated_by: {_yaml_quote('wikigraph')}",
        ]
        if snapshot.known_at is not None:
            lines.append(f"known_at: {_yaml_quote(snapshot.known_at)}")
        lines.extend(
            [
                "---",
                "",
                f"# WikiGraph — {snapshot.namespace_slug}",
                "",
                "Materialized Living Wiki projection generated deterministically from SQLite SoT.",
                "",
                "## Summary",
                "",
                "| Metric | Count |",
                "| --- | ---: |",
                f"| Entities | {len(snapshot.entities)} |",
                f"| Active Claims | {active_cnt} |",
                f"| Disputed Claims | {disputed_cnt} |",
                f"| Historical Claims | {historical_cnt} |",
                f"| Open / Proposed Conflicts | {open_conflicts_cnt} |",
                f"| Pending Observations | {len(snapshot.observations)} |",
                f"| Live Sources | {snapshot.source_count} |",
                "",
                "## Views",
                "",
                "- [[timeline|Timeline]] — Chronological evolution of grounded claims",
                "- [[conflicts|Conflicts]] — Open, proposed, and resolved contradictions",
                "",
                "## Entities",
                "",
            ]
        )

        sorted_ents = self._sorted_entities(snapshot)
        if not sorted_ents:
            lines.extend(["*No entities in this namespace yet.*", ""])
        else:
            lines.extend(
                [
                    "| Entity | Type | Active | Disputed | Historical | Incoming |",
                    "| --- | --- | ---: | ---: | ---: | ---: |",
                ]
            )
            for ent in sorted_ents:
                out_recs = [r for r in snapshot.claims.values() if r.subject_entity_id == ent.id]
                in_cnt = sum(
                    1
                    for r in snapshot.claims.values()
                    if r.object_entity_id == ent.id and r.subject_entity_id != ent.id
                )
                act = sum(1 for r in out_recs if r.version.status == "active")
                disp = sum(1 for r in out_recs if r.version.status == "disputed")
                hist = sum(
                    1 for r in out_recs if r.version.status in ("superseded", "retracted")
                )
                link = self._entity_link(snapshot, ent.id)
                etype = _escape_table_cell(ent.entity_type)
                lines.append(f"| {link} | `{etype}` | {act} | {disp} | {hist} | {in_cnt} |")
            lines.append("")

        return "\n".join(lines).rstrip("\n") + "\n"

    @staticmethod
    def _render_archived_entity_stub(namespace_slug: str, slug: str) -> str:
        lines = [
            "---",
            f"slug: {_yaml_quote(slug)}",
            f"namespace: {_yaml_quote(namespace_slug)}",
            f"status: {_yaml_quote('archived')}",
            f"generated_by: {_yaml_quote('wikigraph')}",
            "---",
            "",
            f"# {slug} (Archived)",
            "",
            (
                "> This entity no longer has active claims in the memory core "
                "(e.g., merged or redacted). Your human notes below have been preserved."
            ),
            "",
        ]
        return "\n".join(lines)


def export_wiki(
    store: MemoryStore,
    namespace: str,
    output_dir: str | Path,
    *,
    incremental: bool = True,
    known_at: str | None = None,
) -> WikiExportResult:
    """Convenience function to compile a Living Wiki from a ``MemoryStore``."""
    return WikiCompiler(store).export(
        namespace=namespace,
        output_dir=output_dir,
        incremental=incremental,
        known_at=known_at,
    )
