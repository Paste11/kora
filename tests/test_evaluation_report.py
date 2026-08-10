"""Unit tests for evaluation.evaluation_report."""

from __future__ import annotations

from pathlib import Path

import pytest

from evaluation.evaluation_report import (
    EvaluationReport,
    EvaluationReportStore,
    new_report_id,
)


@pytest.fixture
def store(tmp_path: Path) -> EvaluationReportStore:
    return EvaluationReportStore(
        database_path=tmp_path / "reports.db",
        report_directory=tmp_path / "reports",
    )


def _make_report(candidate_id: str = "candidate_1", verdict: str = "PROMOTE") -> EvaluationReport:
    return EvaluationReport(
        report_id=new_report_id(),
        candidate_id=candidate_id,
        verdict=verdict,
        score=0.9,
        created_at="2024-01-01T00:00:00",
        test_results={"passed": 10},
        regression_results=[{"name": "boots", "passed": True}],
        chat_benchmark_results=[{"name": "nonempty", "passed": True}],
        benchmark_comparisons=[],
        protected_paths_touched=[],
        reasons=["All checks passed."],
    )


def test_save_and_load_round_trips(store: EvaluationReportStore) -> None:
    report = _make_report()
    store.save(report)

    loaded = store.load(report.report_id)

    assert loaded == report


def test_load_unknown_report_raises_key_error(store: EvaluationReportStore) -> None:
    with pytest.raises(KeyError):
        store.load("does_not_exist")


def test_load_missing_payload_file_raises_runtime_error(store: EvaluationReportStore) -> None:
    report = _make_report()
    store.save(report)

    payload_path = store.report_directory / f"{report.report_id}.json"
    payload_path.unlink()

    with pytest.raises(RuntimeError):
        store.load(report.report_id)


def test_load_corrupt_payload_raises_runtime_error(store: EvaluationReportStore) -> None:
    report = _make_report()
    store.save(report)

    payload_path = store.report_directory / f"{report.report_id}.json"
    payload_path.write_text("{not valid json", encoding="utf-8")

    with pytest.raises(RuntimeError):
        store.load(report.report_id)


def test_list_reports_filters_by_candidate_id(store: EvaluationReportStore) -> None:
    report_a = _make_report(candidate_id="candidate_a")
    report_b = _make_report(candidate_id="candidate_b")
    store.save(report_a)
    store.save(report_b)

    results = store.list_reports(candidate_id="candidate_a")

    assert [r.report_id for r in results] == [report_a.report_id]


def test_list_reports_filters_by_verdict(store: EvaluationReportStore) -> None:
    report_promote = _make_report(verdict="PROMOTE")
    report_reject = _make_report(verdict="REJECT")
    store.save(report_promote)
    store.save(report_reject)

    results = store.list_reports(verdict="REJECT")

    assert [r.report_id for r in results] == [report_reject.report_id]


def test_save_is_idempotent_for_same_report_id(store: EvaluationReportStore) -> None:
    report = _make_report()
    store.save(report)
    store.save(report)

    results = store.list_reports(candidate_id=report.candidate_id)

    assert len(results) == 1


def test_new_report_id_generates_unique_values() -> None:
    ids = {new_report_id() for _ in range(50)}

    assert len(ids) == 50
