"""Eval Suite 2: Entity Resolution Evaluation (Cluster Purity, False-Merge Rate <= 0.02)."""

from __future__ import annotations

from collections import Counter, defaultdict
from typing import Any

from evals.fixtures.se_scenarios import ENTITY_RESOLUTION_FIXTURES
from wikigraph.core.engine import MemoryEngine
from wikigraph.core.models import EntityMention
from wikigraph.llm.base import HashEmbeddingProvider, ScriptedLLMProvider

THRESHOLD_FALSE_MERGE_MAX = 0.02


async def run_entity_resolution_eval() -> dict[str, Any]:
    with MemoryEngine(
        llm=ScriptedLLMProvider(),
        embedder=HashEmbeddingProvider(),
    ) as engine:
        ns = engine.store.ensure_namespace("eval_er")
        assigned: list[tuple[str, str, str]] = []  # (mention, pred_entity_id, gold_cluster)

        for name, etype, gold_cluster in ENTITY_RESOLUTION_FIXTURES:
            resolved = await engine.resolver.resolve(
                namespace_id=ns.id,
                mention=EntityMention(name=name, entity_type=etype),
            )
            assigned.append((name, resolved.entity.id, gold_cluster))

    # Pairwise evaluation over all mention pairs
    n = len(assigned)
    same_gold_total = 0
    same_gold_merged = 0
    diff_gold_total = 0
    false_merges = 0
    false_merge_examples: list[tuple[str, str]] = []

    for i in range(n):
        for j in range(i + 1, n):
            m1, p1, g1 = assigned[i]
            m2, p2, g2 = assigned[j]
            if g1 == g2:
                same_gold_total += 1
                if p1 == p2:
                    same_gold_merged += 1
            else:
                diff_gold_total += 1
                if p1 == p2:
                    false_merges += 1
                    false_merge_examples.append((m1, m2))

    # Cluster purity: for each predicted cluster, sum max gold-label frequency / N
    by_pred: dict[str, list[str]] = defaultdict(list)
    for _, pred_id, gold_cluster in assigned:
        by_pred[pred_id].append(gold_cluster)
    purity_correct = sum(Counter(golds).most_common(1)[0][1] for golds in by_pred.values())
    cluster_purity = purity_correct / n if n > 0 else 1.0

    false_merge_rate = false_merges / diff_gold_total if diff_gold_total > 0 else 0.0
    true_merge_recall = same_gold_merged / same_gold_total if same_gold_total > 0 else 1.0

    passed = false_merge_rate <= THRESHOLD_FALSE_MERGE_MAX and cluster_purity >= 0.95 and true_merge_recall >= 0.90
    return {
        "suite": "entity_resolution",
        "passed": passed,
        "thresholds": {
            "false_merge_rate_max": THRESHOLD_FALSE_MERGE_MAX,
            "cluster_purity_min": 0.95,
            "true_merge_recall_min": 0.90,
        },
        "metrics": {
            "total_mentions": n,
            "predicted_clusters": len(by_pred),
            "cluster_purity": round(cluster_purity, 4),
            "true_merge_recall": round(true_merge_recall, 4),
            "false_merges": false_merges,
            "false_merge_rate": round(false_merge_rate, 6),
            "false_merge_examples": false_merge_examples,
        },
    }
