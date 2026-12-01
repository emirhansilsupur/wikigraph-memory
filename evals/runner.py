"""Unified runner for the 5 independent Evaluation Suites (smoke & 110-scenario benchmark)."""

from __future__ import annotations

import time
from collections.abc import Awaitable, Callable
from typing import Any, Literal

from evals.benchmark import (
    run_contradiction_benchmark,
    run_entity_resolution_benchmark,
    run_extraction_benchmark,
    run_provenance_safety_benchmark,
    run_temporal_benchmark,
)
from evals.suites.contradiction_eval import run_contradiction_eval
from evals.suites.entity_resolution_eval import run_entity_resolution_eval
from evals.suites.extraction_eval import run_extraction_eval
from evals.suites.provenance_safety_eval import run_provenance_safety_eval
from evals.suites.temporal_eval import run_temporal_eval

SUITE_REGISTRY: dict[str, Callable[[], Awaitable[dict[str, Any]]]] = {
    "extraction": run_extraction_eval,
    "entity_resolution": run_entity_resolution_eval,
    "temporal": run_temporal_eval,
    "contradiction": run_contradiction_eval,
    "provenance": run_provenance_safety_eval,
}

BENCHMARK_REGISTRY: dict[str, Callable[[], Awaitable[dict[str, Any]]]] = {
    "extraction": run_extraction_benchmark,
    "entity_resolution": run_entity_resolution_benchmark,
    "temporal": run_temporal_benchmark,
    "contradiction": run_contradiction_benchmark,
    "provenance": run_provenance_safety_benchmark,
}


async def run_all_suites(
    selected_suite: str = "all",
    *,
    scale: Literal["smoke", "benchmark"] = "smoke",
) -> dict[str, Any]:
    registry = BENCHMARK_REGISTRY if scale == "benchmark" else SUITE_REGISTRY
    if selected_suite == "all":
        names = list(registry.keys())
    elif selected_suite in registry:
        names = [selected_suite]
    else:
        raise ValueError(
            f"Unknown suite '{selected_suite}'. Valid options: all, {', '.join(registry)}"
        )

    t0 = time.perf_counter()
    results = [await registry[name]() for name in names]
    elapsed_ms = round((time.perf_counter() - t0) * 1000, 2)
    all_passed = all(r["passed"] for r in results)
    total_scenarios = sum(int(r.get("scenarios", 0)) for r in results)

    report: dict[str, Any] = {
        "scale": scale,
        "all_passed": all_passed,
        "suites_run": len(results),
        "suites_passed": sum(1 for r in results if r["passed"]),
        "duration_ms": elapsed_ms,
        "results": results,
    }
    if total_scenarios > 0:
        report["total_scenarios"] = total_scenarios
    return report
