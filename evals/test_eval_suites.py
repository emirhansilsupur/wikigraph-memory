"""Pytest entry points enforcing Phase 1 exit criteria across all 5 evaluation suites."""

from __future__ import annotations

import pytest

from evals.runner import run_all_suites
from evals.suites.contradiction_eval import run_contradiction_eval
from evals.suites.entity_resolution_eval import run_entity_resolution_eval
from evals.suites.extraction_eval import run_extraction_eval
from evals.suites.provenance_safety_eval import run_provenance_safety_eval
from evals.suites.temporal_eval import run_temporal_eval


@pytest.mark.asyncio
async def test_eval_suite_1_extraction() -> None:
    res = await run_extraction_eval()
    assert res["passed"], res
    assert res["metrics"]["f1"] >= 0.85


@pytest.mark.asyncio
async def test_eval_suite_2_entity_resolution() -> None:
    res = await run_entity_resolution_eval()
    assert res["passed"], res
    assert res["metrics"]["false_merge_rate"] <= 0.02


@pytest.mark.asyncio
async def test_eval_suite_3_temporal_reasoning() -> None:
    res = await run_temporal_eval()
    assert res["passed"], res
    assert res["metrics"]["invented_date_rate"] == 0.0


@pytest.mark.asyncio
async def test_eval_suite_4_contradiction_detection() -> None:
    res = await run_contradiction_eval()
    assert res["passed"], res
    assert res["metrics"]["false_conflict_rate"] <= 0.10


@pytest.mark.asyncio
async def test_eval_suite_5_provenance_and_safety() -> None:
    res = await run_provenance_safety_eval()
    assert res["passed"], res
    assert res["metrics"]["groundedness_rate"] == 1.0
    assert res["metrics"]["redaction_leak_rate"] == 0.0


@pytest.mark.asyncio
async def test_eval_harness_all_suites_pass() -> None:
    report = await run_all_suites("all")
    assert report["all_passed"] is True, report
    assert report["suites_passed"] == 5
