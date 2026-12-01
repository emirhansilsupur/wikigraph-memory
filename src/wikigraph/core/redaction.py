"""Controlled redaction, tombstone transitions, and DERIVED_FROM cascade (INV-5)."""

from __future__ import annotations

from collections import deque

from wikigraph.core.models import ClaimEvent, RedactionResult, generate_id
from wikigraph.core.store import MemoryStore
from wikigraph.core.temporal import normalize_timestamp, utc_now


def redact_source_version(
    store: MemoryStore,
    source_version_id: str,
    reason: str,
    actor_id: str = "admin",
    system_time: str | None = None,
) -> RedactionResult:
    """Physically scrub a source_version and its evidence spans, tombstoning orphaned claims.

    Enforces INV-5 (Controlled Redaction & Tombstone):
      1. Scrub `source_versions.raw_content = NULL`, mark `is_redacted = 1`.
      2. Scrub all `evidence_spans.excerpt = '[REDACTED]'`, mark `is_redacted = 1`.
      3. Scrub any `observations` linked to this source_version.
      4. Re-evaluate every linked claim:
         - If >= 1 non-redacted supporting evidence span remains -> keep active, log event.
         - If 0 live evidence spans remain -> transition to `tombstoned`, scrub claim text,
           and purge from FTS5 + vector indexes.
      5. Cascade over `DERIVED_FROM` edges: inferred claims depending on any tombstoned claim
         that lack independent surviving direct evidence are also tombstoned and purged.
      6. Clean up any open conflicts left with < 2 live contenders.
    """
    sv = store.get_source_version(source_version_id)
    if sv is None:
        raise KeyError(f"SourceVersion not found: {source_version_id}")

    ts = normalize_timestamp(system_time) or utc_now()
    surviving_claims: list[str] = []
    tombstoned_claims: list[str] = []
    cascaded_inferred: list[str] = []

    with store.transaction():
        # 1. Scrub source_version
        store.conn.execute(
            """
            UPDATE source_versions
            SET raw_content = NULL, is_redacted = 1, redaction_reason = ?, redacted_at = ?
            WHERE id = ?
            """,
            (reason, ts, source_version_id),
        )

        # Update parent source status if no unredacted versions remain
        live_ver = store.conn.execute(
            "SELECT 1 FROM source_versions WHERE source_id = ? AND is_redacted = 0 LIMIT 1",
            (sv.source_id,),
        ).fetchone()
        if live_ver is None:
            store.conn.execute(
                "UPDATE sources SET status = 'redacted' WHERE id = ?",
                (sv.source_id,),
            )

        # 2. Scrub evidence_spans bound to this source_version
        span_rows = store.conn.execute(
            "SELECT id FROM evidence_spans WHERE source_version_id = ?",
            (source_version_id,),
        ).fetchall()
        span_ids = [str(r["id"]) for r in span_rows]

        store.conn.execute(
            """
            UPDATE evidence_spans
            SET excerpt = '[REDACTED]', is_redacted = 1
            WHERE source_version_id = ?
            """,
            (source_version_id,),
        )

        # 3. Scrub observations bound to this source_version
        store.conn.execute(
            """
            UPDATE observations
            SET subject_text = '[REDACTED]',
                object_text = '[REDACTED]',
                statement = '[REDACTED]',
                qualifiers_json = '{}',
                status = 'rejected'
            WHERE source_version_id = ?
            """,
            (source_version_id,),
        )

        # 4. Evaluate directly linked claims
        affected_claim_ids: list[str] = []
        if span_ids:
            placeholders = ",".join("?" for _ in span_ids)
            c_rows = store.conn.execute(
                f"SELECT DISTINCT claim_id FROM claim_evidence WHERE evidence_span_id IN ({placeholders})",
                span_ids,
            ).fetchall()
            affected_claim_ids = [str(r["claim_id"]) for r in c_rows]

        newly_tombstoned: deque[str] = deque()

        for cid in affected_claim_ids:
            cur_ver = store.get_current_claim_version(cid)
            if cur_ver is None or cur_ver.status == "tombstoned":
                continue

            live_ev_count = int(
                store.conn.execute(
                    """
                    SELECT COUNT(*) AS cnt
                    FROM claim_evidence ce
                    JOIN evidence_spans es ON es.id = ce.evidence_span_id
                    JOIN source_versions sv2 ON sv2.id = es.source_version_id
                    WHERE ce.claim_id = ?
                      AND ce.support_role IN ('primary', 'corroborating', 'derived_input')
                      AND es.is_redacted = 0
                      AND sv2.is_redacted = 0
                    """,
                    (cid,),
                ).fetchone()["cnt"]
            )

            claim = store.get_claim(cid)
            assert claim is not None

            if live_ev_count > 0:
                surviving_claims.append(cid)
                store._insert_event(
                    ClaimEvent(
                        id=generate_id("cev"),
                        namespace_id=claim.namespace_id,
                        claim_id=cid,
                        event_type="REDACTED",
                        actor_type="human",
                        actor_id=actor_id,
                        source_version_id=source_version_id,
                        payload={
                            "reason": reason,
                            "outcome": "survived",
                            "remaining_live_evidence": live_ev_count,
                        },
                        recorded_at=ts,
                    )
                )
            else:
                _tombstone_and_scrub_claim(
                    store=store,
                    claim_id=cid,
                    reason=reason,
                    actor_id=actor_id,
                    source_version_id=source_version_id,
                    ts=ts,
                )
                tombstoned_claims.append(cid)
                newly_tombstoned.append(cid)

        # 5. Cascade over DERIVED_FROM edges for inferred claims
        visited_tombstoned: set[str] = set(tombstoned_claims)
        while newly_tombstoned:
            parent_id = newly_tombstoned.popleft()
            dep_rows = store.conn.execute(
                """
                SELECT cr.from_claim_id, c.kind
                FROM claim_relations cr
                JOIN claims c ON c.id = cr.from_claim_id
                WHERE cr.to_claim_id = ? AND cr.relation_type = 'DERIVED_FROM'
                """,
                (parent_id,),
            ).fetchall()

            for dep in dep_rows:
                dep_id = str(dep["from_claim_id"])
                if dep_id in visited_tombstoned:
                    continue
                dep_ver = store.get_current_claim_version(dep_id)
                if dep_ver is None or dep_ver.status == "tombstoned":
                    continue

                # Check if dependent claim has independent live primary/corroborating evidence
                independent_direct = int(
                    store.conn.execute(
                        """
                        SELECT COUNT(*) AS cnt
                        FROM claim_evidence ce
                        JOIN evidence_spans es ON es.id = ce.evidence_span_id
                        JOIN source_versions sv2 ON sv2.id = es.source_version_id
                        WHERE ce.claim_id = ?
                          AND ce.support_role IN ('primary', 'corroborating')
                          AND es.is_redacted = 0
                          AND sv2.is_redacted = 0
                        """,
                        (dep_id,),
                    ).fetchone()["cnt"]
                )
                if independent_direct > 0:
                    continue

                _tombstone_and_scrub_claim(
                    store=store,
                    claim_id=dep_id,
                    reason=f"Cascade redaction from parent claim {parent_id}: {reason}",
                    actor_id=actor_id,
                    source_version_id=source_version_id,
                    ts=ts,
                )
                visited_tombstoned.add(dep_id)
                cascaded_inferred.append(dep_id)
                newly_tombstoned.append(dep_id)

        # 6. Reconcile open conflicts containing any tombstoned claim
        all_tombstoned = set(tombstoned_claims) | set(cascaded_inferred)
        if all_tombstoned:
            _reconcile_conflicts_after_tombstone(store, all_tombstoned, actor_id, ts)

    return RedactionResult(
        source_version_id=source_version_id,
        redacted_span_count=len(span_ids),
        surviving_claim_ids=surviving_claims,
        tombstoned_claim_ids=tombstoned_claims,
        cascaded_inferred_claim_ids=cascaded_inferred,
    )


def _tombstone_and_scrub_claim(
    store: MemoryStore,
    claim_id: str,
    reason: str,
    actor_id: str,
    source_version_id: str,
    ts: str,
) -> None:
    """Scrub sensitive literal/statement text on tombstoned claim and purge search indexes."""
    store.conn.execute(
        """
        UPDATE claims
        SET statement = '[REDACTED]',
            object_literal = CASE WHEN object_literal IS NOT NULL THEN '[REDACTED]' ELSE NULL END,
            qualifiers_json = '{}'
        WHERE id = ?
        """,
        (claim_id,),
    )
    store.transition_claim_version(
        claim_id=claim_id,
        new_status="tombstoned",
        event_type="REDACTED",
        actor_type="human",
        actor_id=actor_id,
        source_version_id=source_version_id,
        payload={"reason": reason, "outcome": "tombstoned"},
        system_time=ts,
    )
    store.remove_claim_from_indexes(claim_id)


def _reconcile_conflicts_after_tombstone(
    store: MemoryStore,
    tombstoned_ids: set[str],
    actor_id: str,
    ts: str,
) -> None:
    placeholders = ",".join("?" for _ in tombstoned_ids)
    conflict_rows = store.conn.execute(
        f"""
        SELECT DISTINCT c.id
        FROM conflicts c
        JOIN conflict_claims cc ON cc.conflict_id = c.id
        WHERE c.status IN ('open', 'proposed')
          AND cc.claim_id IN ({placeholders})
        """,
        list(tombstoned_ids),
    ).fetchall()

    for cr in conflict_rows:
        cid = str(cr["id"])
        members = store.conn.execute(
            "SELECT claim_id FROM conflict_claims WHERE conflict_id = ?", (cid,)
        ).fetchall()
        live_contenders: list[str] = []
        for m in members:
            ver = store.get_current_claim_version(m["claim_id"])
            if ver is not None and ver.status not in ("tombstoned", "retracted"):
                live_contenders.append(str(m["claim_id"]))

        if len(live_contenders) <= 1:
            store.conn.execute(
                """
                UPDATE conflicts
                SET status = 'dismissed',
                    summary = '[REDACTED]',
                    resolved_by = ?,
                    resolution_note = 'Auto-dismissed after redaction tombstone',
                    resolved_at = ?
                WHERE id = ?
                """,
                (actor_id, ts, cid),
            )
            for survivor in live_contenders:
                cur = store.get_current_claim_version(survivor)
                if cur is not None and cur.status == "disputed":
                    store.transition_claim_version(
                        claim_id=survivor,
                        new_status="active",
                        event_type="RESOLVED",
                        actor_type="system",
                        actor_id=actor_id,
                        payload={"conflict_id": cid, "reason": "contender_tombstoned"},
                        system_time=ts,
                    )
