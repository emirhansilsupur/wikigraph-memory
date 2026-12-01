"""Bi-temporal utilities and fuzzy date normalization (INV-2 & INV-3)."""

from __future__ import annotations

import calendar
import re
from datetime import UTC, datetime, timedelta

from wikigraph.core.models import (
    ClaimVersion,
    FuzzyTimeBound,
    OverlapMode,
    TemporalCertainty,
)

# Canonical fixed-width UTC ISO-8601 format (27 chars) so SQLite lexicographic
# comparison (<, <=, >, >=) is strictly identical to chronological comparison.
ISO_UTC_FMT = "%Y-%m-%dT%H:%M:%S.%fZ"

_MONTH_NAMES: dict[str, int] = {
    # English
    "january": 1,
    "jan": 1,
    "february": 2,
    "feb": 2,
    "march": 3,
    "mar": 3,
    "april": 4,
    "apr": 4,
    "may": 5,
    "june": 6,
    "jun": 6,
    "july": 7,
    "jul": 7,
    "august": 8,
    "aug": 8,
    "september": 9,
    "sep": 9,
    "sept": 9,
    "october": 10,
    "oct": 10,
    "november": 11,
    "nov": 11,
    "december": 12,
    "dec": 12,
    # Turkish
    "ocak": 1,
    "oca": 1,
    "şubat": 2,
    "subat": 2,
    "şub": 2,
    "sub": 2,
    "mart": 3,
    "nisan": 4,
    "nis": 4,
    "mayıs": 5,
    "mayis": 5,
    "haziran": 6,
    "haz": 6,
    "temmuz": 7,
    "tem": 7,
    "ağustos": 8,
    "agustos": 8,
    "ağu": 8,
    "agu": 8,
    "eylül": 9,
    "eylul": 9,
    "eyl": 9,
    "ekim": 10,
    "eki": 10,
    "kasım": 11,
    "kasim": 11,
    "kas": 11,
    "aralık": 12,
    "aralik": 12,
    "ara": 12,
}

_UNKNOWN_TOKENS = frozenset(
    {
        "",
        "unknown",
        "none",
        "null",
        "n/a",
        "present",
        "current",
        "currently",
        "ongoing",
        "now",
        "tbd",
    }
)

_RE_EXACT_ISO = re.compile(
    r"^\d{4}-\d{2}-\d{2}[T ]\d{2}:\d{2}(?::\d{2}(?:\.\d+)?)?(?:Z|[+-]\d{2}:?\d{2})?$"
)
_RE_ISO_DAY = re.compile(r"^(\d{4})-(\d{2})-(\d{2})$")
_RE_ISO_MONTH = re.compile(r"^(\d{4})-(\d{2})$")
_RE_QUARTER_1 = re.compile(r"^(\d{4})[\s\-_]*[Qq]([1-4])$")
_RE_QUARTER_2 = re.compile(r"^[Qq]([1-4])[\s\-_]*(\d{4})$")
_RE_YEAR = re.compile(r"^(\d{4})$")
_RE_DMY_WORD = re.compile(r"^(\d{1,2})\s+([A-Za-zÇçĞğİıÖöŞşÜü]+)\s*,?\s*(\d{4})$")
_RE_MDY_WORD = re.compile(r"^([A-Za-zÇçĞğİıÖöŞşÜü]+)\s+(\d{1,2})(?:st|nd|rd|th)?\s*,?\s*(\d{4})$")
_RE_MY_WORD = re.compile(r"^([A-Za-zÇçĞğİıÖöŞşÜü]+)\s*,?\s*(\d{4})$")


def format_utc(dt: datetime) -> str:
    """Format a datetime into fixed-width canonical UTC ISO-8601 string."""
    dt = dt.replace(tzinfo=UTC) if dt.tzinfo is None else dt.astimezone(UTC)
    return dt.strftime(ISO_UTC_FMT)


def utc_now() -> str:
    """Return current UTC timestamp in canonical fixed-width format."""
    return format_utc(datetime.now(UTC))


def parse_timestamp(value: str | datetime) -> datetime:
    """Parse an ISO-8601 date or timestamp into a timezone-aware UTC datetime."""
    if isinstance(value, datetime):
        return value.astimezone(UTC) if value.tzinfo else value.replace(tzinfo=UTC)
    text = value.strip()
    if _RE_ISO_DAY.match(text):
        year, month, day = (int(p) for p in text.split("-"))
        return datetime(year, month, day, tzinfo=UTC)
    if text.endswith("Z"):
        text = text[:-1] + "+00:00"
    dt = datetime.fromisoformat(text)
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=UTC)
    return dt.astimezone(UTC)


def normalize_timestamp(value: str | datetime | None) -> str | None:
    """Normalize any ISO-8601 date/timestamp into canonical fixed-width UTC string."""
    if value is None:
        return None
    if isinstance(value, str) and not value.strip():
        return None
    return format_utc(parse_timestamp(value))


def _next_month(year: int, month: int) -> tuple[int, int]:
    if month == 12:
        return year + 1, 1
    return year, month + 1


def _valid_day(year: int, month: int, day: int) -> bool:
    if not (1 <= month <= 12):
        return False
    _, max_day = calendar.monthrange(year, month)
    return 1 <= day <= max_day


def parse_fuzzy_time(raw: str | None) -> FuzzyTimeBound:
    """Parse a raw temporal expression into a FuzzyTimeBound without inventing dates (INV-3).

    Examples:
      - "2026-03-12T10:30:00Z" -> precision='exact', [2026-03-12T10:30:00, 2026-03-12T10:30:00]
      - "2026-03-12"           -> precision='day',   [2026-03-12, 2026-03-13)
      - "Mart 2026"            -> precision='month', [2026-03-01, 2026-04-01)
      - "2026 Q1"              -> precision='quarter', [2026-01-01, 2026-04-01)
      - "2026"                 -> precision='year',  [2026-01-01, 2027-01-01)
      - "sometime soon" / None -> precision='unknown', start=None, end=None
    """
    if raw is None:
        return FuzzyTimeBound()

    cleaned = raw.strip()
    if cleaned.lower() in _UNKNOWN_TOKENS:
        return FuzzyTimeBound(
            raw_expression=cleaned if cleaned else None,
            normalized_start=None,
            normalized_end=None,
            precision="unknown",
        )

    # 1. Exact timestamp
    if _RE_EXACT_ISO.match(cleaned):
        try:
            dt = parse_timestamp(cleaned)
            iso = format_utc(dt)
            return FuzzyTimeBound(
                raw_expression=cleaned,
                normalized_start=iso,
                normalized_end=iso,
                precision="exact",
            )
        except ValueError:
            pass

    # 2. ISO day (YYYY-MM-DD)
    m = _RE_ISO_DAY.match(cleaned)
    if m:
        year, month, day = int(m.group(1)), int(m.group(2)), int(m.group(3))
        if _valid_day(year, month, day):
            start = datetime(year, month, day, tzinfo=UTC)
            end = start + timedelta(days=1)
            return FuzzyTimeBound(
                raw_expression=cleaned,
                normalized_start=format_utc(start),
                normalized_end=format_utc(end),
                precision="day",
            )

    # 3. Quarter (2026 Q1 / Q1 2026 / 2026-Q1)
    m = _RE_QUARTER_1.match(cleaned)
    if m:
        year, quarter = int(m.group(1)), int(m.group(2))
        return _build_quarter_bound(cleaned, year, quarter)

    m = _RE_QUARTER_2.match(cleaned)
    if m:
        quarter, year = int(m.group(1)), int(m.group(2))
        return _build_quarter_bound(cleaned, year, quarter)

    # 4. ISO month (YYYY-MM)
    m = _RE_ISO_MONTH.match(cleaned)
    if m:
        year, month = int(m.group(1)), int(m.group(2))
        if 1 <= month <= 12:
            return _build_month_bound(cleaned, year, month)

    # 5. Day + Month name + Year ("12 Mart 2026", "12 March 2026")
    m = _RE_DMY_WORD.match(cleaned)
    if m:
        day = int(m.group(1))
        month = _MONTH_NAMES.get(m.group(2).lower())
        year = int(m.group(3))
        if month and _valid_day(year, month, day):
            start = datetime(year, month, day, tzinfo=UTC)
            end = start + timedelta(days=1)
            return FuzzyTimeBound(
                raw_expression=cleaned,
                normalized_start=format_utc(start),
                normalized_end=format_utc(end),
                precision="day",
            )

    # 6. Month name + Day + Year ("March 12, 2026")
    m = _RE_MDY_WORD.match(cleaned)
    if m:
        month = _MONTH_NAMES.get(m.group(1).lower())
        day = int(m.group(2))
        year = int(m.group(3))
        if month and _valid_day(year, month, day):
            start = datetime(year, month, day, tzinfo=UTC)
            end = start + timedelta(days=1)
            return FuzzyTimeBound(
                raw_expression=cleaned,
                normalized_start=format_utc(start),
                normalized_end=format_utc(end),
                precision="day",
            )

    # 7. Month name + Year ("Mart 2026", "March 2026")
    m = _RE_MY_WORD.match(cleaned)
    if m:
        month = _MONTH_NAMES.get(m.group(1).lower())
        year = int(m.group(2))
        if month:
            return _build_month_bound(cleaned, year, month)

    # 8. Year only ("2026")
    m = _RE_YEAR.match(cleaned)
    if m:
        year = int(m.group(1))
        if 1900 <= year <= 2999:
            start = datetime(year, 1, 1, tzinfo=UTC)
            end = datetime(year + 1, 1, 1, tzinfo=UTC)
            return FuzzyTimeBound(
                raw_expression=cleaned,
                normalized_start=format_utc(start),
                normalized_end=format_utc(end),
                precision="year",
            )

    # 9. Unparseable / vague expression -> NEVER invent a date (INV-3)
    return FuzzyTimeBound(
        raw_expression=cleaned,
        normalized_start=None,
        normalized_end=None,
        precision="unknown",
    )


def _build_month_bound(raw: str, year: int, month: int) -> FuzzyTimeBound:
    start = datetime(year, month, 1, tzinfo=UTC)
    ny, nm = _next_month(year, month)
    end = datetime(ny, nm, 1, tzinfo=UTC)
    return FuzzyTimeBound(
        raw_expression=raw,
        normalized_start=format_utc(start),
        normalized_end=format_utc(end),
        precision="month",
    )


def _build_quarter_bound(raw: str, year: int, quarter: int) -> FuzzyTimeBound:
    start_month = (quarter - 1) * 3 + 1
    start = datetime(year, start_month, 1, tzinfo=UTC)
    if quarter == 4:
        end = datetime(year + 1, 1, 1, tzinfo=UTC)
    else:
        end = datetime(year, start_month + 3, 1, tzinfo=UTC)
    return FuzzyTimeBound(
        raw_expression=raw,
        normalized_start=format_utc(start),
        normalized_end=format_utc(end),
        precision="quarter",
    )


def evaluate_temporal_match(
    version: ClaimVersion,
    valid_at: str,
    overlap_mode: OverlapMode = "plausible",
    is_current_query: bool = False,
) -> tuple[bool, TemporalCertainty]:
    """Evaluate whether a ClaimVersion holds at `valid_at` and compute its temporal certainty.

    Implements Section 4.4 of ARCHITECTURE.md:
      - `strict`: valid_from_end <= T AND (valid_until_start IS NULL OR valid_until_start > T)
      - `plausible`: (valid_from_start IS NULL OR valid_from_start <= T)
                     AND (valid_until_end IS NULL OR valid_until_end > T)
      - `certainty`:
          * 'certain': satisfies strict bounds
          * 'plausible': falls inside a fuzzy start or end boundary
          * 'observed_only': valid_from is unknown; validity rests on observed_at
    """
    if version.status in ("retracted", "tombstoned"):
        return False, "observed_only"

    # A superseded claim with no explicit valid_until cannot be treated as active
    # at the current moment, nor after the system superseded it without a later end.
    if (
        version.status == "superseded"
        and not version.valid_until.is_known
        and (is_current_query or valid_at >= version.system_from)
    ):
        return False, "observed_only"

    t = normalize_timestamp(valid_at)
    assert t is not None

    vf = version.valid_from
    vu = version.valid_until

    # Check end boundary first (strict vs plausible)
    if vu.is_known:
        assert vu.normalized_start is not None and vu.normalized_end is not None
        if vu.precision == "exact":
            end_strict_ok = vu.normalized_start > t
            end_plausible_ok = vu.normalized_start > t
        else:
            end_strict_ok = vu.normalized_start > t
            end_plausible_ok = vu.normalized_end > t
    else:
        end_strict_ok = True
        end_plausible_ok = True

    if not end_plausible_ok:
        return False, "observed_only"

    # Check start boundary
    if not vf.is_known:
        # Unknown valid_from -> cannot satisfy strict certainty
        if overlap_mode == "strict":
            return False, "observed_only"
        return True, "observed_only"

    assert vf.normalized_start is not None and vf.normalized_end is not None
    start_strict_ok = vf.normalized_end <= t
    start_plausible_ok = vf.normalized_start <= t

    if not start_plausible_ok:
        return False, "observed_only"

    if start_strict_ok and end_strict_ok:
        return True, "certain"

    if overlap_mode == "strict":
        return False, "plausible"

    return True, "plausible"


def is_strictly_newer(
    new_from: FuzzyTimeBound,
    new_source_created_at: str | None,
    old_from: FuzzyTimeBound,
    old_observed_at: str | None,
) -> bool:
    """Return True iff the new claim is provably strictly newer in real-world valid time.

    Guarantees:
      - Ambiguous or overlapping fuzzy intervals (e.g., "2026 Q1" vs "2026-02-15") return False.
      - Two undated sources ingested back-to-back do NOT falsely supersede each other solely
        from transaction/recorded time; real-world `valid_from` or `source_created_at` is needed.
    """
    new_src_ts = normalize_timestamp(new_source_created_at)
    old_obs_ts = normalize_timestamp(old_observed_at)

    if new_from.is_known and old_from.is_known:
        assert new_from.normalized_start is not None
        assert old_from.normalized_start is not None
        assert old_from.normalized_end is not None
        if old_from.precision == "exact":
            return new_from.normalized_start > old_from.normalized_start
        return new_from.normalized_start >= old_from.normalized_end

    if new_from.is_known and not old_from.is_known:
        assert new_from.normalized_start is not None
        if old_obs_ts is None:
            return False
        return new_from.normalized_start > old_obs_ts

    if not new_from.is_known and old_from.is_known:
        assert old_from.normalized_start is not None and old_from.normalized_end is not None
        if new_src_ts is None:
            return False
        if old_from.precision == "exact":
            return new_src_ts > old_from.normalized_start
        return new_src_ts >= old_from.normalized_end

    # Both have unknown valid_from: rely only on explicit source_created_at vs old observed_at
    if new_src_ts is not None and old_obs_ts is not None:
        return new_src_ts > old_obs_ts

    return False


def temporal_intervals_overlap(
    a_from: FuzzyTimeBound,
    a_until: FuzzyTimeBound,
    b_from: FuzzyTimeBound,
    b_until: FuzzyTimeBound,
) -> bool:
    """Return True if two claims' valid-time intervals could overlap."""
    # If a ends strictly before b starts -> no overlap
    if a_until.is_known and b_from.is_known:
        assert a_until.normalized_end is not None and b_from.normalized_start is not None
        if a_until.normalized_end <= b_from.normalized_start:
            return False
    # If b ends strictly before a starts -> no overlap
    if b_until.is_known and a_from.is_known:
        assert b_until.normalized_end is not None and a_from.normalized_start is not None
        if b_until.normalized_end <= a_from.normalized_start:
            return False
    return True
