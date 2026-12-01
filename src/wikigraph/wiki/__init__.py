"""Phase 3 Living Wiki — deterministic Obsidian-compatible Markdown projection."""

from wikigraph.wiki.compiler import MANIFEST_FILENAME, WikiCompiler, export_wiki
from wikigraph.wiki.human_notes import (
    DEFAULT_HUMAN_NOTES_PLACEHOLDER,
    HUMAN_NOTES_END,
    HUMAN_NOTES_START,
    extract_human_notes,
    has_custom_human_notes,
    render_human_notes_section,
)
from wikigraph.wiki.slugs import assign_entity_slugs, slugify

__all__ = [
    "DEFAULT_HUMAN_NOTES_PLACEHOLDER",
    "HUMAN_NOTES_END",
    "HUMAN_NOTES_START",
    "MANIFEST_FILENAME",
    "WikiCompiler",
    "assign_entity_slugs",
    "export_wiki",
    "extract_human_notes",
    "has_custom_human_notes",
    "render_human_notes_section",
    "slugify",
]
