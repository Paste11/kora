"""Unit tests for evaluation.test_runner."""

from __future__ import annotations

from pathlib import Path

import pytest

from config.supervisor_config import EvaluationConfig
from evaluation.test_runner import TestRunner, WorkspaceContainmentError
from supervisor.process_manager import ProcessResult


class FakeProcessManager:
    """A stand-in ProcessManager that returns a canned result without running anything."""

    def __init__(self, result: ProcessResult) -> None:
        self.result = result
        self.calls: list[dict] = []

    def run(self, command, working_directory, timeout_seconds=None, environment=None):
        self.calls.append(
            {
                "command": list(command),
                "working_directory": working_directory,
                "timeout_seconds": timeout_seconds,
            }
        )
        return self.result


JUNIT_XML_ALL_PASSED = """<?xml version="1.0" encoding="utf-8"?>
<testsuites><testsuite name="pytest" tests="3" failures="0" errors="0" skipped="0"></testsuite></testsuites>
"""

JUNIT_XML_SOME_FAILED = """<?xml version="1.0" encoding="utf-8"?>
<testsuites><testsuite name="pytest" tests="5" failures="2" errors="1" skipped="0"></testsuite></testsuites>
"""


def _make_candidate(tmp_path: Path) -> tuple[Path, Path]:
    candidate_root = tmp_path / "candidates"
    candidate_directory = candidate_root / "candidate_1"
    candidate_directory.mkdir(parents=True)
    return candidate_directory, candidate_root


def test_all_passed_result_is_reported_correctly(tmp_path: Path) -> None:
    candidate_directory, candidate_root = _make_candidate(tmp_path)
    report_directory = tmp_path / "reports"

    junit_path = report_directory / "junit.xml"

    process_manager = FakeProcessManager(
        ProcessResult(
            command=["python", "-m", "pytest"],
            exit_code=0,
            stdout="3 passed",
            stderr="",
            duration_seconds=1.0,
            timed_out=False,
        )
    )

    runner = TestRunner(process_manager=process_manager, config=EvaluationConfig())

    # The fake process manager doesn't actually write the JUnit XML file, so
    # write it ourselves to simulate what a real pytest invocation would do.
    report_directory.mkdir(parents=True, exist_ok=True)
    junit_path.write_text(JUNIT_XML_ALL_PASSED, encoding="utf-8")

    result = runner.run(candidate_directory, candidate_root, report_directory)

    assert result.all_passed is True
    assert result.passed == 3
    assert result.failed == 0


def test_failed_tests_are_reported_correctly(tmp_path: Path) -> None:
    candidate_directory, candidate_root = _make_candidate(tmp_path)
    report_directory = tmp_path / "reports"
    report_directory.mkdir(parents=True, exist_ok=True)

    junit_path = report_directory / "junit.xml"
    junit_path.write_text(JUNIT_XML_SOME_FAILED, encoding="utf-8")

    process_manager = FakeProcessManager(
        ProcessResult(
            command=["python", "-m", "pytest"],
            exit_code=1,
            stdout="",
            stderr="",
            duration_seconds=1.0,
            timed_out=False,
        )
    )

    runner = TestRunner(process_manager=process_manager, config=EvaluationConfig())
    result = runner.run(candidate_directory, candidate_root, report_directory)

    assert result.all_passed is False
    assert result.failed == 2
    assert result.errors == 1
    assert result.passed == 2


def test_timeout_produces_zeroed_counts_and_timed_out_flag(tmp_path: Path) -> None:
    candidate_directory, candidate_root = _make_candidate(tmp_path)
    report_directory = tmp_path / "reports"

    process_manager = FakeProcessManager(
        ProcessResult(
            command=["python", "-m", "pytest"],
            exit_code=None,
            stdout="",
            stderr="",
            duration_seconds=300.0,
            timed_out=True,
        )
    )

    runner = TestRunner(process_manager=process_manager, config=EvaluationConfig())
    result = runner.run(candidate_directory, candidate_root, report_directory)

    assert result.timed_out is True
    assert result.passed == 0
    assert result.all_passed is False


def test_missing_junit_xml_produces_parse_error(tmp_path: Path) -> None:
    candidate_directory, candidate_root = _make_candidate(tmp_path)
    report_directory = tmp_path / "reports"

    process_manager = FakeProcessManager(
        ProcessResult(
            command=["python", "-m", "pytest"],
            exit_code=0,
            stdout="",
            stderr="",
            duration_seconds=1.0,
            timed_out=False,
        )
    )

    runner = TestRunner(process_manager=process_manager, config=EvaluationConfig())
    result = runner.run(candidate_directory, candidate_root, report_directory)

    # `all_passed` only inspects exit code/failed/errors/timed_out, so a
    # process manager reporting a zero exit code with an unparsed (zero
    # counts) JUnit file is not itself flagged here; downstream callers
    # (e.g. Evaluator) must check `parse_error` explicitly, which is why
    # this test asserts on `parse_error` rather than `all_passed`.
    assert result.parse_error is not None


def test_malformed_junit_xml_produces_parse_error(tmp_path: Path) -> None:
    candidate_directory, candidate_root = _make_candidate(tmp_path)
    report_directory = tmp_path / "reports"
    report_directory.mkdir(parents=True, exist_ok=True)

    junit_path = report_directory / "junit.xml"
    junit_path.write_text("<not valid xml", encoding="utf-8")

    process_manager = FakeProcessManager(
        ProcessResult(
            command=["python", "-m", "pytest"],
            exit_code=0,
            stdout="",
            stderr="",
            duration_seconds=1.0,
            timed_out=False,
        )
    )

    runner = TestRunner(process_manager=process_manager, config=EvaluationConfig())
    result = runner.run(candidate_directory, candidate_root, report_directory)

    assert result.parse_error is not None


def test_working_directory_outside_candidate_root_raises(tmp_path: Path) -> None:
    candidate_directory, candidate_root = _make_candidate(tmp_path)
    outside_directory = tmp_path / "outside"
    outside_directory.mkdir()

    process_manager = FakeProcessManager(
        ProcessResult(
            command=["python", "-m", "pytest"],
            exit_code=0,
            stdout="",
            stderr="",
            duration_seconds=1.0,
            timed_out=False,
        )
    )

    runner = TestRunner(process_manager=process_manager, config=EvaluationConfig())

    with pytest.raises(WorkspaceContainmentError):
        runner.run(outside_directory, candidate_root, tmp_path / "reports")


def test_raw_output_is_persisted(tmp_path: Path) -> None:
    candidate_directory, candidate_root = _make_candidate(tmp_path)
    report_directory = tmp_path / "reports"
    report_directory.mkdir(parents=True, exist_ok=True)
    (report_directory / "junit.xml").write_text(JUNIT_XML_ALL_PASSED, encoding="utf-8")

    process_manager = FakeProcessManager(
        ProcessResult(
            command=["python", "-m", "pytest"],
            exit_code=0,
            stdout="hello from pytest",
            stderr="",
            duration_seconds=1.0,
            timed_out=False,
        )
    )

    runner = TestRunner(process_manager=process_manager, config=EvaluationConfig())
    result = runner.run(candidate_directory, candidate_root, report_directory)

    raw_output = Path(result.raw_output_path).read_text(encoding="utf-8")
    assert "hello from pytest" in raw_output


def test_real_pytest_subprocess_runs_a_passing_test(tmp_path: Path) -> None:
    """One real, slower end-to-end check that the actual subprocess path works."""

    candidate_directory = tmp_path / "candidate_real"
    candidate_directory.mkdir()
    (candidate_directory / "test_sample.py").write_text(
        "def test_always_passes():\n    assert True\n",
        encoding="utf-8",
    )

    report_directory = tmp_path / "reports_real"

    runner = TestRunner()
    result = runner.run(
        candidate_directory,
        candidate_directory.parent,
        report_directory,
        timeout_seconds=60.0,
    )

    assert result.timed_out is False
    assert result.passed == 1
    assert result.all_passed is True
