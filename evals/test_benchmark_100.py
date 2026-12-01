"""Pytest gate for the expanded 110-scenario Phase 4 Evaluation Benchmark."""

from __future__ import annotations

import pytest

from evals.runner import run_all_suites


@pytest.mark.asyncio
async def test_phase4_expanded_100plus_benchmark_passes_all_suites() -> None:
    report = await run_all_suites(selected_suite="all", scale="benchmark")
    assert report["scale"] == "benchmark"
    assert report["total_scenarios"] >= 100
    assert report["suites_run"] == 5
    assert report["all_passed"] is True, f"Benchmark failed: {report}"

    by_suite = {r["suite"]: r for r in report["results"]}
    assert by_suite["extraction"]["metrics"]["f1"] >= 0.85
    assert by_suite["entity_resolution"]["metrics"]["false_merge_rate"] <= 0.02
    assert by_suite["temporal_reasoning"]["metrics"]["invented_date_rate"] == 0.0
    assert by_suite["contradiction_detection"]["metrics"]["false_conflict_rate"] <= 0.10
    assert by_suite["provenance_and_safety"]["metrics"]["groundedness_rate"] == 1.0
    assert by_suite["provenance_and_safety"]["metrics"]["redaction_leak_rate"] == 0.0
