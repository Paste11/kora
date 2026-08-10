"""Runs a candidate's pytest suite in strict workspace isolation.

Purpose
-------
Evaluating a candidate means actually running its tests — but only
ever inside that candidate's own isolated directory, never against
production. This module is the only place that invokes pytest for
evaluation purposes, and it refuses to run anywhere outside the
candidate's workspace.

Responsibilities
-----------------
- Launch ``python -m pytest`` via ``supervisor.process_manager`` inside
  a candidate's workspace directory.
- Use ``--junit-xml`` for structured, parseable results instead of
  parsing pytest's console text output. JUnit XML is produced natively
  by pytest (no new dependency: ``xml.etree.ElementTree`` is standard
  library), and is far less fragile than scraping the "X passed, Y
  failed" summary line.
- Persist the raw stdout/stderr and the JUnit XML into the candidate's
  report directory for later audit/debugging.
- Refuse to run if the requested working directory is not contained
  inside the expected candidate root (a defense-in-depth check against
  ever accidentally testing production in place).
- Support running the full suite or a targeted subset of test paths.

Inputs
------
A candidate workspace directory, the project's candidate root (for the
containment check), an output/report directory, an optional list of
targeted test paths, and a timeout.

Outputs
-------
A ``TestRunResult`` with pass/fail/error/skipped counts, duration, exit
code, and the paths of the saved raw output and JUnit XML.

Dependencies
------------
``supervisor.process_manager.ProcessManager``,
``xml.etree.ElementTree`` (standard library).

Failure Modes
--------------
- The working directory is not inside ``candidate_root`` ->
  ``WorkspaceContainmentError`` is raised before any subprocess starts.
- pytest times out -> ``TestRunResult.timed_out`` is True and counts
  are all zero (results could not be parsed).
- The JUnit XML file is missing or malformed after the run -> counts
  fall back to zero with ``parse_error`` set, but the raw exit code and
  output are still preserved so a human can inspect what happened.

Future Expansion
-----------------
- Per-test timing breakdown for flaky-test detection.
"""

from __future__ import annotations

import xml.etree.ElementTree as ElementTree
from dataclasses import dataclass
from pathlib import Path

from config.supervisor_config import EvaluationConfig
from supervisor.process_manager import ProcessManager


class WorkspaceContainmentError(RuntimeError):
    """Raised when a test run is requested outside the candidate's own root."""


@dataclass
class TestRunResult:
    """The structured outcome of running a candidate's pytest suite."""

    exit_code: int | None
    passed: int
    failed: int
    errors: int
    skipped: int
    duration_seconds: float
    timed_out: bool
    raw_output_path: str
    junit_xml_path: str | None
    parse_error: str | None = None

    @property
    def all_passed(self) -> bool:
        return (
            not self.timed_out
            and self.exit_code == 0
            and self.failed == 0
            and self.errors == 0
        )


class TestRunner:
    """Runs a candidate's pytest suite, strictly contained to its workspace."""

    def __init__(
        self,
        process_manager: ProcessManager | None = None,
        config: EvaluationConfig | None = None,
    ) -> None:
        self.process_manager = process_manager or ProcessManager()
        self.config = config or EvaluationConfig()

    def run(
        self,
        candidate_directory: Path,
        candidate_root: Path,
        report_directory: Path,
        test_paths: list[str] | None = None,
        timeout_seconds: float | None = None,
    ) -> TestRunResult:
        candidate_directory = Path(candidate_directory).resolve()
        candidate_root = Path(candidate_root).resolve()

        if candidate_root not in candidate_directory.parents and candidate_directory != candidate_root:
            raise WorkspaceContainmentError(
                f"Refusing to run tests outside the candidate root: "
                f"{candidate_directory} is not inside {candidate_root}."
            )

        report_directory = Path(report_directory)
        report_directory.mkdir(parents=True, exist_ok=True)

        junit_xml_path = report_directory / "junit.xml"
        raw_output_path = report_directory / "pytest_output.txt"

        command = [
            "python",
            "-m",
            "pytest",
            "-q",
            f"--junit-xml={junit_xml_path}",
        ]
        command.extend(test_paths or [])

        result = self.process_manager.run(
            command=command,
            working_directory=candidate_directory,
            timeout_seconds=(
                timeout_seconds
                if timeout_seconds is not None
                else self.config.candidate_test_timeout_seconds
            ),
        )

        raw_output_path.write_text(
            f"$ {' '.join(command)}\n\n--- stdout ---\n{result.stdout}\n"
            f"\n--- stderr ---\n{result.stderr}\n",
            encoding="utf-8",
        )

        if result.timed_out:
            return TestRunResult(
                exit_code=result.exit_code,
                passed=0,
                failed=0,
                errors=0,
                skipped=0,
                duration_seconds=result.duration_seconds,
                timed_out=True,
                raw_output_path=str(raw_output_path),
                junit_xml_path=None,
                parse_error="pytest timed out before completion.",
            )

        counts, parse_error = self._parse_junit_xml(junit_xml_path)

        return TestRunResult(
            exit_code=result.exit_code,
            passed=counts["passed"],
            failed=counts["failed"],
            errors=counts["errors"],
            skipped=counts["skipped"],
            duration_seconds=result.duration_seconds,
            timed_out=False,
            raw_output_path=str(raw_output_path),
            junit_xml_path=str(junit_xml_path) if junit_xml_path.exists() else None,
            parse_error=parse_error,
        )

    @staticmethod
    def _parse_junit_xml(junit_xml_path: Path) -> tuple[dict[str, int], str | None]:
        default_counts = {"passed": 0, "failed": 0, "errors": 0, "skipped": 0}

        if not junit_xml_path.exists():
            return default_counts, "JUnit XML report was not produced."

        try:
            tree = ElementTree.parse(junit_xml_path)
        except ElementTree.ParseError as error:
            return default_counts, f"JUnit XML report was malformed: {error}"

        root = tree.getroot()
        suite = root if root.tag == "testsuite" else root.find("testsuite")

        if suite is None:
            return default_counts, "JUnit XML report had no <testsuite> element."

        total = int(suite.get("tests", "0"))
        failed = int(suite.get("failures", "0"))
        errors = int(suite.get("errors", "0"))
        skipped = int(suite.get("skipped", "0"))
        passed = max(total - failed - errors - skipped, 0)

        return (
            {"passed": passed, "failed": failed, "errors": errors, "skipped": skipped},
            None,
        )
