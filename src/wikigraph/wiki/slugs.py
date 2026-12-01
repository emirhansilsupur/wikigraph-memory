"""Deterministic, collision-safe filename slug generation for Living Wiki pages."""

from __future__ import annotations

import re
import unicodedata
from collections import defaultdict
from collections.abc import Iterable

from wikigraph.core.models import Entity

_TURKISH_FOLD = str.maketrans(
    {
        "ı": "i",
        "İ": "i",
        "ğ": "g",
        "Ğ": "g",
        "ü": "u",
        "Ü": "u",
        "ş": "s",
        "Ş": "s",
        "ö": "o",
        "Ö": "o",
        "ç": "c",
        "Ç": "c",
    }
)
_NON_ALNUM_RE = re.compile(r"[^a-z0-9]+")


def slugify(text: str, fallback: str = "entity") -> str:
    """Convert an entity canonical name into a clean, deterministic ASCII filename slug."""
    folded = text.translate(_TURKISH_FOLD)
    decomposed = unicodedata.normalize("NFKD", folded)
    ascii_only = decomposed.encode("ascii", "ignore").decode("ascii").lower()
    slug = _NON_ALNUM_RE.sub("-", ascii_only).strip("-")
    return slug or fallback


def assign_entity_slugs(entities: Iterable[Entity]) -> dict[str, str]:
    """Deterministically assign unique filename slugs to a collection of entities.

    Entities with unique base slugs keep `<slug>`. Colliding entities receive a
    stable `<slug>-<short_id>` suffix ordered deterministically by entity ID.
    """
    ordered = sorted(entities, key=lambda e: (e.canonical_name.lower(), e.id))
    by_base: dict[str, list[Entity]] = defaultdict(list)
    for ent in ordered:
        by_base[slugify(ent.canonical_name)].append(ent)

    assigned: dict[str, str] = {}
    used_slugs: set[str] = set()

    for base in sorted(by_base):
        group = sorted(by_base[base], key=lambda e: e.id)
        if len(group) == 1 and base not in used_slugs:
            assigned[group[0].id] = base
            used_slugs.add(base)
            continue

        for ent in group:
            # Strip prefix like 'ent_' and take a short deterministic suffix
            raw_suffix = ent.id.split("_", 1)[-1]
            suffix_len = 6
            candidate = f"{base}-{raw_suffix[-suffix_len:]}"
            while candidate in used_slugs:
                suffix_len += 2
                if suffix_len <= len(raw_suffix):
                    candidate = f"{base}-{raw_suffix[-suffix_len:]}"
                else:
                    candidate = f"{base}-{raw_suffix}-{len(used_slugs)}"
            assigned[ent.id] = candidate
            used_slugs.add(candidate)

    return assigned
