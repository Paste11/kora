"""Timing and resource benchmarks with baseline comparison.

Purpose
-------
Correctness alone is not enough to trust a candidate: it should not be
dramatically slower or heavier than what is currently running. This
module measures a fixed list of timing/resource metrics for a
candidate and can compare them against a baseline (typically the
current production version's own benchmark results).

Responsibilities
-----------------
- Time a caller-supplied zero-argument callable and record the
  duration under a named metric (startup, core init, memory
  write/recall latency, knowledge insert/query latency, chat response
  time, mission execution time, test suite duration).
- Measure candidate disk usage for a given directory.
- Measure peak memory usage on Windows when practical, degrading
  gracefully (recording ``None``) when the required OS interface is
  unavailable rather than failing the whole run.
- Compare a candidate's ``BenchmarkReport`` against a baseline report
  and classify each shared metric as improved, roughly equal, or
  regressed by a configurable ratio.

Inputs
------
Named zero-argument callables to time, a directory to measure disk
usage for, and (for comparison) a baseline ``BenchmarkReport``.

Outputs
-------
A ``BenchmarkReport`` (metric name -> ``BenchmarkMetric``), and,
when comparing, a list of ``BenchmarkComparison``.

Dependencies
------------
The standard library only (``time``, ``shutil`` for disk usage). Peak
memory usage uses ``resource`` when available (not on Windows) or is
otherwise skipped; this is documented honestly rather than faked.

Failure Modes
--------------
- A timed callable raising an exception propagates to the caller: a
  benchmark that cannot even complete is a benchmark failure the
  evaluator needs to see, not something to silently swallow.

Future Expansion
-----------------
- Windows-specific peak working-set measurement via ``psutil`` if that
  dependency is ever justified.
"""

from __future__ import annotations

import shutil
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable


@dataclass
class BenchmarkMetric:
    """A single named, timed (or measured) benchmark result."""

    name: str
    value: float
    unit: str


@dataclass
class BenchmarkReport:
    """A named collection of benchmark metrics for one candidate/version."""

    label: str
    metrics: dict[str, BenchmarkMetric] = field(default_factory=dict)


@dataclass
class BenchmarkComparison:
    """How one candidate metric compares against its baseline counterpart."""

    name: str
    candidate_value: float
    baseline_value: float
    ratio: float
    classification: str  # "improved", "roughly_equal", "regressed", "critical_regression"


class BenchmarkRunner:
    """Times callables and directories, and compares results against a baseline."""

    def __init__(
        self,
        manual_review_regression_ratio: float = 1.2,
        critical_regression_ratio: float = 1.5,
    ) -> None:
        self.manual_review_regression_ratio = manual_review_regression_ratio
        self.critical_regression_ratio = critical_regression_ratio

    def time_metric(
        self,
        report: BenchmarkReport,
        name: str,
        callable_to_time: Callable[[], object],
    ) -> object:
        """Time ``callable_to_time``, record it under ``name`` in ``report``, and return its result."""

        start = time.monotonic()
        result = callable_to_time()
        duration = time.monotonic() - start

        report.metrics[name] = BenchmarkMetric(name=name, value=duration, unit="seconds")
        return result

    def measure_disk_usage(self, report: BenchmarkReport, name: str, directory: Path) -> None:
        directory_path = Path(directory)
        total_bytes = sum(
            path.stat().st_size for path in directory_path.rglob("*") if path.is_file()
        )

        report.metrics[name] = BenchmarkMetric(
            name=name, value=float(total_bytes), unit="bytes"
        )

    def measure_peak_memory_usage(self, report: BenchmarkReport, name: str) -> None:
        """Record peak memory usage if the platform supports it; otherwise skip gracefully."""

        try:
            import resource  # Unavailable on Windows; this is expected there.

            peak_kilobytes = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
            report.metrics[name] = BenchmarkMetric(
                name=name, value=float(peak_kilobytes), unit="kilobytes"
            )
        except ImportError:
            # Windows has no `resource` module. We document this limitation
            # rather than faking a number: the metric is simply absent.
            return

    def compare(
        self, candidate: BenchmarkReport, baseline: BenchmarkReport
    ) -> list[BenchmarkComparison]:
        comparisons: list[BenchmarkComparison] = []

        for name, candidate_metric in candidate.metrics.items():
            baseline_metric = baseline.metrics.get(name)

            if baseline_metric is None or baseline_metric.value <= 0:
                continue

            ratio = candidate_metric.value / baseline_metric.value

            if ratio >= self.critical_regression_ratio:
                classification = "critical_regression"
            elif ratio >= self.manual_review_regression_ratio:
                classification = "regressed"
            elif ratio <= 1.0:
                classification = "improved"
            else:
                classification = "roughly_equal"

            comparisons.append(
                BenchmarkComparison(
                    name=name,
                    candidate_value=candidate_metric.value,
                    baseline_value=baseline_metric.value,
                    ratio=ratio,
                    classification=classification,
                )
            )

        return comparisons

    @staticmethod
    def has_critical_regression(comparisons: list[BenchmarkComparison]) -> bool:
        return any(
            comparison.classification == "critical_regression"
            for comparison in comparisons
        )

    @staticmethod
    def has_manual_review_regression(comparisons: list[BenchmarkComparison]) -> bool:
        return any(
            comparison.classification in ("regressed", "critical_regression")
            for comparison in comparisons
        )
