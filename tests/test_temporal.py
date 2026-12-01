"""Unit tests for fuzzy temporal parsing and bi-temporal matching (INV-2 & INV-3)."""

from wikigraph.core.models import ClaimVersion
from wikigraph.core.temporal import (
    evaluate_temporal_match,
    is_strictly_newer,
    normalize_timestamp,
    parse_fuzzy_time,
)


def test_parse_fuzzy_time_precisions() -> None:
    exact = parse_fuzzy_time("2026-03-12T09:30:00Z")
    assert exact.precision == "exact"
    assert exact.normalized_start == "2026-03-12T09:30:00.000000Z"
    assert exact.normalized_end == "2026-03-12T09:30:00.000000Z"

    day = parse_fuzzy_time("2026-03-12")
    assert day.precision == "day"
    assert day.normalized_start == "2026-03-12T00:00:00.000000Z"
    assert day.normalized_end == "2026-03-13T00:00:00.000000Z"

    month_tr = parse_fuzzy_time("Mart 2026")
    assert month_tr.precision == "month"
    assert month_tr.normalized_start == "2026-03-01T00:00:00.000000Z"
    assert month_tr.normalized_end == "2026-04-01T00:00:00.000000Z"

    quarter = parse_fuzzy_time("2026 Q1")
    assert quarter.precision == "quarter"
    assert quarter.normalized_start == "2026-01-01T00:00:00.000000Z"
    assert quarter.normalized_end == "2026-04-01T00:00:00.000000Z"

    quarter_rev = parse_fuzzy_time("Q4 2026")
    assert quarter_rev.precision == "quarter"
    assert quarter_rev.normalized_start == "2026-10-01T00:00:00.000000Z"
    assert quarter_rev.normalized_end == "2027-01-01T00:00:00.000000Z"

    year = parse_fuzzy_time("2026")
    assert year.precision == "year"
    assert year.normalized_start == "2026-01-01T00:00:00.000000Z"
    assert year.normalized_end == "2027-01-01T00:00:00.000000Z"


def test_parse_fuzzy_time_never_invents_dates() -> None:
    for vague in (None, "", "unknown", "ongoing", "sometime late spring", "soon"):
        bound = parse_fuzzy_time(vague)
        assert bound.precision == "unknown"
        assert bound.normalized_start is None
        assert bound.normalized_end is None
        assert not bound.is_known


def test_evaluate_temporal_match_fuzzy_quarter_strict_vs_plausible() -> None:
    ver = ClaimVersion(
        id="cver_1",
        claim_id="clm_1",
        version_no=1,
        status="active",
        confidence=0.95,
        valid_from=parse_fuzzy_time("2026 Q1"),
        observed_at=normalize_timestamp("2026-03-20"),
        system_from=normalize_timestamp("2026-03-20") or "",
    )

    # Before Q1 -> excluded in both modes
    assert evaluate_temporal_match(ver, "2025-12-15", "plausible")[0] is False
    assert evaluate_temporal_match(ver, "2025-12-15", "strict")[0] is False

    # Inside Q1 (Feb 15) -> plausible in plausible mode, excluded in strict mode
    ok_plaus, cert_plaus = evaluate_temporal_match(ver, "2026-02-15", "plausible")
    assert ok_plaus is True
    assert cert_plaus == "plausible"
    assert evaluate_temporal_match(ver, "2026-02-15", "strict")[0] is False

    # After Q1 (Apr 15) -> certain in both modes
    ok_strict, cert_strict = evaluate_temporal_match(ver, "2026-04-15", "strict")
    assert ok_strict is True
    assert cert_strict == "certain"


def test_evaluate_temporal_match_observed_only() -> None:
    ver = ClaimVersion(
        id="cver_obs",
        claim_id="clm_obs",
        version_no=1,
        status="active",
        confidence=0.9,
        valid_from=parse_fuzzy_time(None),
        observed_at=normalize_timestamp("2026-03-10"),
        system_from=normalize_timestamp("2026-03-10") or "",
    )
    ok_p, cert_p = evaluate_temporal_match(ver, "2026-03-15", "plausible")
    assert ok_p is True
    assert cert_p == "observed_only"

    ok_s, _ = evaluate_temporal_match(ver, "2026-03-15", "strict")
    assert ok_s is False


def test_is_strictly_newer_respects_fuzzy_overlap() -> None:
    q1 = parse_fuzzy_time("2026 Q1")
    mid_q1 = parse_fuzzy_time("2026-02-15")
    after_q1 = parse_fuzzy_time("2026-04-05")

    assert is_strictly_newer(mid_q1, None, q1, None) is False
    assert is_strictly_newer(after_q1, None, q1, None) is True

    # Undated simultaneous ingest should never be treated as strictly newer
    unk = parse_fuzzy_time(None)
    assert is_strictly_newer(unk, None, unk, "2026-03-01T00:00:00Z") is False
