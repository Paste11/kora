"""Combines every evaluation signal into one deterministic verdict.

Purpose
-------
This is the single place that decides whether a candidate is fit to
move forward, by combining the candidate's test results
(``test_runner.py``), regression scenario results
(``regression_suite.py``), chat behavior benchmarks
(``chat_benchmarks.py``), performance benchmark comparisons
(``benchmark_runner.py``), and whether any protected production paths
were touched (``supervisor.protected_paths``). Nothing here ever asks a
language model for an opinion; the verdict is a pure function of these
already-deterministic signals.

Responsibilities
-----------------
- Accept the already-computed results from each evaluation subsystem
  (this module does not itself decide *how* to run tests/regressions/
  benchmarks; ``Evaluator.evaluate`` orchestrates the collaborators,
  but each collaborator's own module remains the authority on how it
  works).
- Compute one overall numeric score in ``[0.0, 1.0]``.
- Reach one of four verdicts: ``PROMOTE``, ``REJECT``,
  ``MANUAL_REVIEW``, or ``INCONCLUSIVE`` (used only when the test run
  itself timed out or could not be parsed, since no other verdict can
  be trusted in that situation).
- Build and persist a durable ``EvaluationReport`` describing exactly
  why the verdict was reached.

Design note: this module does not itself define a "PROBATION" verdict.
Probation is a post-*promotion* monitoring stage owned by
``promotion.probation_monitor``; every promoted candidate passes
through it regardless of how confidently it evaluated, so it is not a
distinct evaluator outcome.

Inputs
------
A candidate id/directory, the results from each evaluation
subsystem, the list of files the candidate changed (for the
protected-path check), and optionally a baseline ``BenchmarkReport`` to
compare against.

Outputs
-------
An ``EvaluationVerdict`` plus the persisted ``EvaluationReport``.

Dependencies
------------
``evaluation.test_runner``, ``evaluation.regression_suite``,
``evaluation.chat_benchmarks``, ``evaluation.benchmark_runner``,
``evaluation.evaluation_report``, ``supervisor.protected_paths``,
``core.audit_log``, ``config.supervisor_config.EvaluationConfig``.

Failure Modes
--------------
- The test run timed out or its results could not be parsed -> verdict
  is ``INCONCLUSIVE`` regardless of every other signal (an evaluation
  is worthless if we cannot even confirm the tests ran).
- Any protected path was touched -> verdict is ``MANUAL_REVIEW``
  regardless of every other signal.
- A critical benchmark regression occurred -> verdict is ``REJECT``.

Future Expansion
-----------------
- Configurable per-signal weighting instead of the fixed weights used
  here.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from pathlib import Path
from typing import Any, Callable

from config.supervisor_config import EvaluationConfig
from core.audit_log import AuditLog
from evaluation.benchmark_runner import BenchmarkComparison, BenchmarkRunner
from evaluation.chat_benchmarks import ChatBenchmarkResult
from evaluation.evaluation_report import (
    EvaluationReport,
    EvaluationReportStore,
    new_report_id,
)
from evaluation.regression_suite import RegressionResult
from evaluation.test_runner import TestRunResult
from supervisor.protected_paths import filter_protected_paths


class EvaluationVerdict(str, Enum):
    """The four possible outcomes of evaluating a candidate."""

    PROMOTE = "PROMOTE"
    REJECT = "REJECT"
    MANUAL_REVIEW = "MANUAL_REVIEW"
    INCONCLUSIVE = "INCONCLUSIVE"


@dataclass
class EvaluationOutcome:
    """The verdict reached, its score, and the persisted report."""

    verdict: EvaluationVerdict
    score: float
    reasons: list[str]
    report: EvaluationReport


@dataclass
class EvaluationProducers:
    """Callables that produce each raw signal for one candidate.

    Bundled so a caller (typically whatever wires up a
    ``Supervisor(evaluator=...)``) can construct an ``Evaluator`` that is
    already scoped to a specific candidate's workspace, test runner,
    regression scenarios, and benchmark baseline. This is what lets
    ``Supervisor.evaluate_candidate(candidate_id)`` call
    ``evaluator.evaluate(candidate_id)`` with a single argument while
    ``evaluate_from_results`` itself stays a small, pure function of
    plain data for unit testing.
    """

    run_tests: "Callable[[str], TestRunResult]"
    run_regressions: "Callable[[str], list[RegressionResult]]"
    run_chat_benchmarks: "Callable[[str], list[ChatBenchmarkResult]]"
    run_benchmark_comparisons: "Callable[[str], list[BenchmarkComparison]]"
    changed_files: "Callable[[str], list[str]]"


class Evaluator:
    """Combines test/regression/benchmark/protected-path signals into a verdict."""

    def __init__(
        self,
        config: EvaluationConfig | None = None,
        report_store: EvaluationReportStore | None = None,
        audit_log: AuditLog | None = None,
        benchmark_runner: BenchmarkRunner | None = None,
        producers: "EvaluationProducers | None" = None,
    ) -> None:
        self.config = config or EvaluationConfig()
        self.report_store = report_store or EvaluationReportStore()
        self.audit = audit_log or AuditLog()
        self.benchmark_runner = benchmark_runner or BenchmarkRunner(
            manual_review_regression_ratio=self.config.manual_review_benchmark_regression_ratio,
            critical_regression_ratio=self.config.critical_benchmark_regression_ratio,
        )
        self.producers = producers

    def evaluate(self, candidate_id: str) -> EvaluationOutcome:
        """Run every configured producer for ``candidate_id`` and reach a verdict.

        This is the entry point ``supervisor.supervisor.Supervisor``
        duck-types against (``evaluator.evaluate(candidate_id)``). It
        requires ``producers`` to have been supplied at construction
        time, since running tests/regressions/benchmarks always needs
        candidate-specific context (a workspace directory, a bound
        ``Kora`` factory, etc.) that this generic class cannot invent.
        """

        if self.producers is None:
            raise RuntimeError(
                "Evaluator.evaluate(candidate_id) requires 'producers' to "
                "have been configured; use evaluate_from_results(...) "
                "directly if you already have the raw results in hand."
            )

        return self.evaluate_from_results(
            candidate_id=candidate_id,
            test_result=self.producers.run_tests(candidate_id),
            regression_results=self.producers.run_regressions(candidate_id),
            chat_results=self.producers.run_chat_benchmarks(candidate_id),
            benchmark_comparisons=self.producers.run_benchmark_comparisons(candidate_id),
            changed_files=self.producers.changed_files(candidate_id),
        )

    def evaluate_from_results(
        self,
        candidate_id: str,
        test_result: TestRunResult,
        regression_results: list[RegressionResult],
        chat_results: list[ChatBenchmarkResult],
        benchmark_comparisons: list[BenchmarkComparison] | None = None,
        changed_files: list[str] | None = None,
    ) -> EvaluationOutcome:
        """Reach a verdict for one candidate and persist the report.

        Every argument is a result already produced by the
        corresponding evaluation subsystem; this method's only job is
        to combine them, never to run them itself, so that each
        subsystem remains independently testable and this method's
        decision logic stays a small, pure function of plain data.
        """

        benchmark_comparisons = benchmark_comparisons or []
        changed_files = changed_files or []
        reasons: list[str] = []

        protected_paths_touched = filter_protected_paths(changed_files)

        # An inconclusive test run makes every other signal untrustworthy:
        # we cannot claim a candidate is safe when we don't even know
        # whether its tests actually ran and finished.
        if test_result.timed_out or test_result.parse_error is not None:
            reasons.append(
                "Test run was inconclusive: "
                + (test_result.parse_error or "the run timed out.")
            )
            return self._finalize(
                candidate_id=candidate_id,
                verdict=EvaluationVerdict.INCONCLUSIVE,
                score=0.0,
                reasons=reasons,
                test_result=test_result,
                regression_results=regression_results,
                chat_results=chat_results,
                benchmark_comparisons=benchmark_comparisons,
                protected_paths_touched=protected_paths_touched,
            )

        test_score = self._test_score(test_result)
        regression_score = self._ratio_score(regression_results, key=lambda r: r.passed)
        chat_score = self._ratio_score(chat_results, key=lambda r: r.passed)

        has_critical_regression = BenchmarkRunner.has_critical_regression(
            benchmark_comparisons
        )
        has_manual_review_regression = BenchmarkRunner.has_manual_review_regression(
            benchmark_comparisons
        )

        score = (test_score * 0.4) + (regression_score * 0.35) + (chat_score * 0.25)

        if not test_result.all_passed:
            reasons.append(
                f"{test_result.failed} test(s) failed and "
                f"{test_result.errors} errored."
            )

        failed_regressions = [r for r in regression_results if not r.passed]
        if failed_regressions:
            reasons.append(
                "Regression scenario(s) failed: "
                + ", ".join(r.name for r in failed_regressions)
            )

        failed_chat_checks = [r for r in chat_results if not r.passed]
        if failed_chat_checks:
            reasons.append(
                "Chat benchmark(s) failed: "
                + ", ".join(r.name for r in failed_chat_checks)
            )

        if has_critical_regression:
            reasons.append("A critical performance regression was detected.")

        if has_manual_review_regression and not has_critical_regression:
            reasons.append("A performance regression requires manual review.")

        if protected_paths_touched:
            reasons.append(
                "Protected production path(s) were changed: "
                + ", ".join(protected_paths_touched)
            )

        verdict = self._decide(
            score=score,
            test_result=test_result,
            regression_results=regression_results,
            chat_results=chat_results,
            has_critical_regression=has_critical_regression,
            has_manual_review_regression=has_manual_review_regression,
            protected_paths_touched=protected_paths_touched,
        )

        if not reasons:
            reasons.append("All checks passed.")

        return self._finalize(
            candidate_id=candidate_id,
            verdict=verdict,
            score=score,
            reasons=reasons,
            test_result=test_result,
            regression_results=regression_results,
            chat_results=chat_results,
            benchmark_comparisons=benchmark_comparisons,
            protected_paths_touched=protected_paths_touched,
        )

    def _decide(
        self,
        score: float,
        test_result: TestRunResult,
        regression_results: list[RegressionResult],
        chat_results: list[ChatBenchmarkResult],
        has_critical_regression: bool,
        has_manual_review_regression: bool,
        protected_paths_touched: list[str],
    ) -> EvaluationVerdict:
        # Protected-path changes always require a human, no matter how
        # good every other signal looks.
        if protected_paths_touched:
            return EvaluationVerdict.MANUAL_REVIEW

        if self.config.require_full_test_suite and not test_result.all_passed:
            return EvaluationVerdict.REJECT

        if any(not result.passed for result in regression_results):
            return EvaluationVerdict.REJECT

        if any(not result.passed for result in chat_results):
            return EvaluationVerdict.REJECT

        if has_critical_regression:
            return EvaluationVerdict.REJECT

        if has_manual_review_regression:
            return EvaluationVerdict.MANUAL_REVIEW

        if score >= self.config.minimum_evaluation_score:
            return EvaluationVerdict.PROMOTE

        return EvaluationVerdict.REJECT

    @staticmethod
    def _test_score(test_result: TestRunResult) -> float:
        total = test_result.passed + test_result.failed + test_result.errors
        if total == 0:
            return 0.0

        return test_result.passed / total

    @staticmethod
    def _ratio_score(results: list[Any], key: Any) -> float:
        if not results:
            return 1.0

        passed = sum(1 for result in results if key(result))
        return passed / len(results)

    def _finalize(
        self,
        candidate_id: str,
        verdict: EvaluationVerdict,
        score: float,
        reasons: list[str],
        test_result: TestRunResult,
        regression_results: list[RegressionResult],
        chat_results: list[ChatBenchmarkResult],
        benchmark_comparisons: list[BenchmarkComparison],
        protected_paths_touched: list[str],
    ) -> EvaluationOutcome:
        from dataclasses import asdict
        from datetime import datetime

        report = EvaluationReport(
            report_id=new_report_id(),
            candidate_id=candidate_id,
            verdict=verdict.value,
            score=score,
            created_at=datetime.now().isoformat(timespec="seconds"),
            test_results=asdict(test_result),
            regression_results=[asdict(result) for result in regression_results],
            chat_benchmark_results=[asdict(result) for result in chat_results],
            benchmark_comparisons=[asdict(result) for result in benchmark_comparisons],
            protected_paths_touched=protected_paths_touched,
            reasons=reasons,
        )

        self.report_store.save(report)

        self.audit.record(
            action="evaluate_candidate",
            status=verdict.value,
            module="evaluation.evaluator",
            details={
                "candidate_id": candidate_id,
                "score": score,
                "reasons": reasons,
                "report_id": report.report_id,
            },
            risk="low" if verdict == EvaluationVerdict.PROMOTE else "medium",
        )

        return EvaluationOutcome(
            verdict=verdict, score=score, reasons=reasons, report=report
        )
