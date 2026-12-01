"""Eval Suite 1: Extraction Evaluation (Precision / Recall / F1, Qualifier Accuracy)."""

from __future__ import annotations

from typing import Any

from evals.fixtures.se_scenarios import EXTRACTION_FIXTURES
from wikigraph.core.engine import MemoryEngine
from wikigraph.core.registry import normalize_alias, normalize_predicate, normalize_qualifiers
from wikigraph.llm.base import HashEmbeddingProvider, HeuristicLLMProvider

THRESHOLD_F1 = 0.85


async def run_extraction_eval() -> dict[str, Any]:
    tp = 0
    fp = 0
    fn = 0
    qual_total = 0
    qual_correct = 0
    obs_checks_passed = 0
    obs_checks_total = 0

    for fx in EXTRACTION_FIXTURES:
        with MemoryEngine(
            llm=HeuristicLLMProvider(),
            embedder=HashEmbeddingProvider(),
        ) as engine:
            res = await engine.ingest_source(
                namespace=f"eval_ext_{fx.name}",
                uri=fx.uri,
                title=fx.name,
                raw_content=fx.raw_content,
                source_type=fx.source_type,
                domain_category=fx.domain_category,
            )
            q = await engine.query_memory(namespace=f"eval_ext_{fx.name}", query="")

            obs_checks_total += 1
            if len(res.created_observation_ids) == fx.expected_observation_count:
                obs_checks_passed += 1

            pred_map: dict[tuple[str, str, str], dict[str, str]] = {}
            for c in q.claims:
                key = (
                    normalize_alias(c.subject.canonical_name),
                    normalize_predicate(c.predicate),
                    normalize_alias(c.object.value),
                )
                pred_map[key] = normalize_qualifiers(c.qualifiers)

            gold_map: dict[tuple[str, str, str], dict[str, str]] = {
                (
                    normalize_alias(g.subject),
                    normalize_predicate(g.predicate),
                    normalize_alias(g.object_value),
                ): normalize_qualifiers(g.qualifiers)
                for g in fx.expected_claims
            }

            for gk, g_quals in gold_map.items():
                if gk in pred_map:
                    tp += 1
                    qual_total += 1
                    if pred_map[gk] == g_quals:
                        qual_correct += 1
                else:
                    fn += 1

            for pk in pred_map:
                if pk not in gold_map:
                    fp += 1

    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0
    qual_acc = qual_correct / qual_total if qual_total > 0 else 1.0

    passed = f1 >= THRESHOLD_F1 and qual_acc >= 0.85
    return {
        "suite": "extraction",
        "passed": passed,
        "thresholds": {"f1_min": THRESHOLD_F1, "qualifier_accuracy_min": 0.85},
        "metrics": {
            "tp": tp,
            "fp": fp,
            "fn": fn,
            "precision": round(precision, 4),
            "recall": round(recall, 4),
            "f1": round(f1, 4),
            "qualifier_accuracy": round(qual_acc, 4),
            "observation_routing_accuracy": round(obs_checks_passed / max(1, obs_checks_total), 4),
        },
    }
