"""Unit tests for evaluation.evaluator."""

from __future__ import annotations

from pathlib import Path

import pytest

from config.supervisor_config import EvaluationConfig
from core.audit_log import AuditLog
from evaluation.benchmark_runner import BenchmarkComparison
from evaluation.chat_benchmarks import ChatBenchmarkResult
from evaluation.evaluation_report import EvaluationReportStore
from evaluation.evaluator import EvaluationProducers, Evaluator, EvaluationVerdict
from evaluation.regression_suite import RegressionResult
from evaluation.test_runner import TestRunResult


@pytest.fixture
def evaluator(tmp_path: Path) -> Evaluator:
    return Evaluator(
        config=EvaluationConfig(),
        report_store=EvaluationReportStore(
            database_path=tmp_path / "reports.db",
            report_directory=tmp_path / "reports",
        ),
        audit_log=AuditLog(log_directory=tmp_path / "logs"),
    )


def _passing_test_result(passed: int = 10) -> TestRunResult:
    return TestRunResult(
        exit_code=0,
        passed=passed,
        failed=0,
        errors=0,
        skipped=0,
        duration_seconds=1.0,
        timed_out=False,
        raw_output_path="output.txt",
        junit_xml_path="junit.xml",
    )


def _failing_test_result() -> TestRunResult:
    return TestRunResult(
        exit_code=1,
        passed=8,
        failed=2,
        errors=0,
        skipped=0,
        duration_seconds=1.0,
        timed_out=False,
        raw_output_path="output.txt",
        junit_xml_path="junit.xml",
    )


def _timed_out_test_result() -> TestRunResult:
    return TestRunResult(
        exit_code=None,
        passed=0,
        failed=0,
        errors=0,
        skipped=0,
        duration_seconds=300.0,
        timed_out=True,
        raw_output_path="output.txt",
        junit_xml_path=None,
        parse_error="pytest timed out before completion.",
    )


def _passing_regressions() -> list[RegressionResult]:
    return [
        RegressionResult(name="boots", passed=True, message="ok", duration_seconds=0.1),
        RegressionResult(name="calls_ella", passed=True, message="ok", duration_seconds=0.1),
    ]


def _passing_chat_results() -> list[ChatBenchmarkResult]:
    return [
        ChatBenchmarkResult(name="nonempty", passed=True, message="ok"),
        ChatBenchmarkResult(name="printable", passed=True, message="ok"),
    ]


def test_all_signals_passing_yields_promote(evaluator: Evaluator) -> None:
    outcome = evaluator.evaluate_from_results(
        candidate_id="candidate_1",
        test_result=_passing_test_result(),
        regression_results=_passing_regressions(),
        chat_results=_passing_chat_results(),
    )

    assert outcome.verdict == EvaluationVerdict.PROMOTE
    assert outcome.score >= evaluator.config.minimum_evaluation_score


def test_failing_tests_yields_reject(evaluator: Evaluator) -> None:
    outcome = evaluator.evaluate_from_results(
        candidate_id="candidate_1",
        test_result=_failing_test_result(),
        regression_results=_passing_regressions(),
        chat_results=_passing_chat_results(),
    )

    assert outcome.verdict == EvaluationVerdict.REJECT


def test_timed_out_tests_yields_inconclusive(evaluator: Evaluator) -> None:
    outcome = evaluator.evaluate_from_results(
        candidate_id="candidate_1",
        test_result=_timed_out_test_result(),
        regression_results=_passing_regressions(),
        chat_results=_passing_chat_results(),
    )

    assert outcome.verdict == EvaluationVerdict.INCONCLUSIVE


def test_failing_regression_yields_reject(evaluator: Evaluator) -> None:
    regressions = [
        RegressionResult(name="boots", passed=False, message="crashed", duration_seconds=0.1),
    ]

    outcome = evaluator.evaluate_from_results(
        candidate_id="candidate_1",
        test_result=_passing_test_result(),
        regression_results=regressions,
        chat_results=_passing_chat_results(),
    )

    assert outcome.verdict == EvaluationVerdict.REJECT


def test_failing_chat_benchmark_yields_reject(evaluator: Evaluator) -> None:
    chat_results = [
        ChatBenchmarkResult(name="nonempty", passed=False, message="empty"),
    ]

    outcome = evaluator.evaluate_from_results(
        candidate_id="candidate_1",
        test_result=_passing_test_result(),
        regression_results=_passing_regressions(),
        chat_results=chat_results,
    )

    assert outcome.verdict == EvaluationVerdict.REJECT


def test_critical_benchmark_regression_yields_reject(evaluator: Evaluator) -> None:
    comparisons = [
        BenchmarkComparison(
            name="startup",
            candidate_value=10.0,
            baseline_value=1.0,
            ratio=10.0,
            classification="critical_regression",
        )
    ]

    outcome = evaluator.evaluate_from_results(
        candidate_id="candidate_1",
        test_result=_passing_test_result(),
        regression_results=_passing_regressions(),
        chat_results=_passing_chat_results(),
        benchmark_comparisons=comparisons,
    )

    assert outcome.verdict == EvaluationVerdict.REJECT


def test_manual_review_benchmark_regression_yields_manual_review(evaluator: Evaluator) -> None:
    comparisons = [
        BenchmarkComparison(
            name="startup",
            candidate_value=1.3,
            baseline_value=1.0,
            ratio=1.3,
            classification="regressed",
        )
    ]

    outcome = evaluator.evaluate_from_results(
        candidate_id="candidate_1",
        test_result=_passing_test_result(),
        regression_results=_passing_regressions(),
        chat_results=_passing_chat_results(),
        benchmark_comparisons=comparisons,
    )

    assert outcome.verdict == EvaluationVerdict.MANUAL_REVIEW


def test_protected_path_change_forces_manual_review_even_when_perfect(
    evaluator: Evaluator,
) -> None:
    outcome = evaluator.evaluate_from_results(
        candidate_id="candidate_1",
        test_result=_passing_test_result(),
        regression_results=_passing_regressions(),
        chat_results=_passing_chat_results(),
        changed_files=["supervisor/supervisor.py"],
    )

    assert outcome.verdict == EvaluationVerdict.MANUAL_REVIEW
    assert "supervisor/supervisor.py" in outcome.report.protected_paths_touched


def test_non_protected_path_change_does_not_force_manual_review(
    evaluator: Evaluator,
) -> None:
    outcome = evaluator.evaluate_from_results(
        candidate_id="candidate_1",
        test_result=_passing_test_result(),
        regression_results=_passing_regressions(),
        chat_results=_passing_chat_results(),
        changed_files=["brain/some_new_module.py"],
    )

    assert outcome.verdict == EvaluationVerdict.PROMOTE


def test_outcome_report_is_persisted_and_reloadable(evaluator: Evaluator) -> None:
    outcome = evaluator.evaluate_from_results(
        candidate_id="candidate_1",
        test_result=_passing_test_result(),
        regression_results=_passing_regressions(),
        chat_results=_passing_chat_results(),
    )

    reloaded = evaluator.report_store.load(outcome.report.report_id)

    assert reloaded.candidate_id == "candidate_1"
    assert reloaded.verdict == EvaluationVerdict.PROMOTE.value


def test_reasons_include_all_passed_when_nothing_wrong(evaluator: Evaluator) -> None:
    outcome = evaluator.evaluate_from_results(
        candidate_id="candidate_1",
        test_result=_passing_test_result(),
        regression_results=_passing_regressions(),
        chat_results=_passing_chat_results(),
    )

    assert outcome.reasons == ["All checks passed."]


def test_evaluate_without_producers_raises_runtime_error(evaluator: Evaluator) -> None:
    with pytest.raises(RuntimeError):
        evaluator.evaluate("candidate_1")


def test_evaluate_with_producers_orchestrates_full_pipeline(tmp_path: Path) -> None:
    producers = EvaluationProducers(
        run_tests=lambda candidate_id: _passing_test_result(),
        run_regressions=lambda candidate_id: _passing_regressions(),
        run_chat_benchmarks=lambda candidate_id: _passing_chat_results(),
        run_benchmark_comparisons=lambda candidate_id: [],
        changed_files=lambda candidate_id: [],
    )

    evaluator = Evaluator(
        config=EvaluationConfig(),
        report_store=EvaluationReportStore(
            database_path=tmp_path / "reports.db",
            report_directory=tmp_path / "reports",
        ),
        audit_log=AuditLog(log_directory=tmp_path / "logs"),
        producers=producers,
    )

    outcome = evaluator.evaluate("candidate_1")

    assert outcome.verdict == EvaluationVerdict.PROMOTE


def test_evaluate_with_producers_forces_manual_review_for_protected_paths(
    tmp_path: Path,
) -> None:
    producers = EvaluationProducers(
        run_tests=lambda candidate_id: _passing_test_result(),
        run_regressions=lambda candidate_id: _passing_regressions(),
        run_chat_benchmarks=lambda candidate_id: _passing_chat_results(),
        run_benchmark_comparisons=lambda candidate_id: [],
        changed_files=lambda candidate_id: ["supervisor/supervisor.py"],
    )

    evaluator = Evaluator(
        config=EvaluationConfig(),
        report_store=EvaluationReportStore(
            database_path=tmp_path / "reports.db",
            report_directory=tmp_path / "reports",
        ),
        audit_log=AuditLog(log_directory=tmp_path / "logs"),
        producers=producers,
    )

    outcome = evaluator.evaluate("candidate_1")

    assert outcome.verdict == EvaluationVerdict.MANUAL_REVIEW
