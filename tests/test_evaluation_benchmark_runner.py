"""Unit tests for evaluation.benchmark_runner."""

from __future__ import annotations

import time
from pathlib import Path

import pytest

from evaluation.benchmark_runner import BenchmarkReport, BenchmarkRunner


@pytest.fixture
def runner() -> BenchmarkRunner:
    return BenchmarkRunner(
        manual_review_regression_ratio=1.2,
        critical_regression_ratio=1.5,
    )


def test_time_metric_records_duration_and_returns_result(runner: BenchmarkRunner) -> None:
    report = BenchmarkReport(label="candidate")

    result = runner.time_metric(report, "sample", lambda: "done")

    assert result == "done"
    assert "sample" in report.metrics
    assert report.metrics["sample"].unit == "seconds"
    assert report.metrics["sample"].value >= 0.0


def test_time_metric_propagates_exceptions(runner: BenchmarkRunner) -> None:
    report = BenchmarkReport(label="candidate")

    def boom() -> None:
        raise RuntimeError("kaboom")

    with pytest.raises(RuntimeError):
        runner.time_metric(report, "sample", boom)


def test_measure_disk_usage_sums_file_sizes(runner: BenchmarkRunner, tmp_path: Path) -> None:
    (tmp_path / "a.txt").write_text("hello", encoding="utf-8")
    (tmp_path / "b.txt").write_text("world!!", encoding="utf-8")

    report = BenchmarkReport(label="candidate")
    runner.measure_disk_usage(report, "disk", tmp_path)

    assert report.metrics["disk"].value == pytest.approx(12.0)
    assert report.metrics["disk"].unit == "bytes"


def test_measure_peak_memory_usage_does_not_raise(runner: BenchmarkRunner) -> None:
    report = BenchmarkReport(label="candidate")
    # Should either record a metric (POSIX) or skip gracefully (Windows);
    # either way it must never raise.
    runner.measure_peak_memory_usage(report, "peak_memory")


def test_compare_classifies_improved_metric(runner: BenchmarkRunner) -> None:
    candidate = BenchmarkReport(label="candidate")
    baseline = BenchmarkReport(label="baseline")
    runner.time_metric(candidate, "startup", lambda: None)
    candidate.metrics["startup"].value = 0.5
    runner.time_metric(baseline, "startup", lambda: None)
    baseline.metrics["startup"].value = 1.0

    comparisons = runner.compare(candidate, baseline)

    assert comparisons[0].classification == "improved"


def test_compare_classifies_roughly_equal_metric(runner: BenchmarkRunner) -> None:
    candidate = BenchmarkReport(label="candidate")
    baseline = BenchmarkReport(label="baseline")
    runner.time_metric(candidate, "startup", lambda: None)
    candidate.metrics["startup"].value = 1.05
    runner.time_metric(baseline, "startup", lambda: None)
    baseline.metrics["startup"].value = 1.0

    comparisons = runner.compare(candidate, baseline)

    assert comparisons[0].classification == "roughly_equal"


def test_compare_classifies_regressed_metric(runner: BenchmarkRunner) -> None:
    candidate = BenchmarkReport(label="candidate")
    baseline = BenchmarkReport(label="baseline")
    runner.time_metric(candidate, "startup", lambda: None)
    candidate.metrics["startup"].value = 1.3
    runner.time_metric(baseline, "startup", lambda: None)
    baseline.metrics["startup"].value = 1.0

    comparisons = runner.compare(candidate, baseline)

    assert comparisons[0].classification == "regressed"


def test_compare_classifies_critical_regression_metric(runner: BenchmarkRunner) -> None:
    candidate = BenchmarkReport(label="candidate")
    baseline = BenchmarkReport(label="baseline")
    runner.time_metric(candidate, "startup", lambda: None)
    candidate.metrics["startup"].value = 2.0
    runner.time_metric(baseline, "startup", lambda: None)
    baseline.metrics["startup"].value = 1.0

    comparisons = runner.compare(candidate, baseline)

    assert comparisons[0].classification == "critical_regression"


def test_compare_skips_metrics_missing_from_baseline(runner: BenchmarkRunner) -> None:
    candidate = BenchmarkReport(label="candidate")
    baseline = BenchmarkReport(label="baseline")
    runner.time_metric(candidate, "only_in_candidate", lambda: None)

    comparisons = runner.compare(candidate, baseline)

    assert comparisons == []


def test_has_critical_regression_detects_it(runner: BenchmarkRunner) -> None:
    candidate = BenchmarkReport(label="candidate")
    baseline = BenchmarkReport(label="baseline")
    runner.time_metric(candidate, "startup", lambda: None)
    candidate.metrics["startup"].value = 3.0
    runner.time_metric(baseline, "startup", lambda: None)
    baseline.metrics["startup"].value = 1.0

    comparisons = runner.compare(candidate, baseline)

    assert BenchmarkRunner.has_critical_regression(comparisons) is True


def test_has_manual_review_regression_true_for_regressed_or_critical(
    runner: BenchmarkRunner,
) -> None:
    candidate = BenchmarkReport(label="candidate")
    baseline = BenchmarkReport(label="baseline")
    runner.time_metric(candidate, "startup", lambda: None)
    candidate.metrics["startup"].value = 1.3
    runner.time_metric(baseline, "startup", lambda: None)
    baseline.metrics["startup"].value = 1.0

    comparisons = runner.compare(candidate, baseline)

    assert BenchmarkRunner.has_manual_review_regression(comparisons) is True


def test_has_manual_review_regression_false_when_all_fine(runner: BenchmarkRunner) -> None:
    candidate = BenchmarkReport(label="candidate")
    baseline = BenchmarkReport(label="baseline")
    runner.time_metric(candidate, "startup", lambda: None)
    candidate.metrics["startup"].value = 1.0
    runner.time_metric(baseline, "startup", lambda: None)
    baseline.metrics["startup"].value = 1.0

    comparisons = runner.compare(candidate, baseline)

    assert BenchmarkRunner.has_manual_review_regression(comparisons) is False
