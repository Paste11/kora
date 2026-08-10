"""Runs a workspace's own tests before it is ever frozen into a candidate.

Purpose
-------
Freezing a workspace into a candidate and running the full evaluation
pipeline (``evaluation.evaluator.Evaluator``) is relatively expensive.
This module gives the self-development loop a fast, cheap check —
"do this workspace's own tests pass?" — before committing to that cost,
using the exact same safe, JUnit-XML-based mechanics as
``evaluation.test_runner.TestRunner``, just scoped to a *workspace*
directory instead of a frozen *candidate* directory.

Design note: this module deliberately reuses
``evaluation.test_runner.TestRunner`` rather than re-implementing
pytest invocation. The only thing that differs between "run a
workspace's tests" and "run a candidate's tests" is which root
directory the containment check is performed against; everything else
(subprocess safety, JUnit parsing, timeout handling) is identical and
must not be duplicated.

Responsibilities
-----------------
- Run a workspace's pytest suite via ``evaluation.test_runner.TestRunner``,
  containment-checked against the workspace root rather than the
  candidate root.

Inputs
------
A workspace directory, the workspace root (for containment), a report
directory, and an optional timeout.

Outputs
-------
A ``TestRunResult`` (re-exported from ``evaluation.test_runner`` — the
result shape is identical; only the containment boundary differs).

Dependencies
------------
``evaluation.test_runner.TestRunner``.

Failure Modes
--------------
Identical to ``evaluation.test_runner.TestRunner`` — see that module's
docstring.

Future Expansion
-----------------
- Running only the tests affected by a proposal's changed files instead
  of the whole workspace's suite.
"""

from __future__ import annotations

from pathlib import Path

from config.supervisor_config import EvaluationConfig
from evaluation.test_runner import TestRunner, TestRunResult, WorkspaceContainmentError
from supervisor.process_manager import ProcessManager

__all__ = ["SandboxTestRunner", "TestRunResult", "WorkspaceContainmentError"]


class SandboxTestRunner:
    """Runs a workspace's own pytest suite, contained to the workspace root."""

    def __init__(
        self,
        process_manager: ProcessManager | None = None,
        config: EvaluationConfig | None = None,
    ) -> None:
        self._test_runner = TestRunner(
            process_manager=process_manager or ProcessManager(),
            config=config or EvaluationConfig(),
        )

    def run(
        self,
        workspace_directory: Path,
        workspace_root: Path,
        report_directory: Path,
        test_paths: list[str] | None = None,
        timeout_seconds: float | None = None,
    ) -> TestRunResult:
        """Run the pytest suite living inside ``workspace_directory``.

        ``workspace_directory`` must be contained inside
        ``workspace_root`` (typically ``config.settings.WORKSPACE_DIRECTORY``);
        this is enforced by the underlying ``TestRunner`` exactly as it
        enforces candidate containment.
        """

        return self._test_runner.run(
            candidate_directory=workspace_directory,
            candidate_root=workspace_root,
            report_directory=report_directory,
            test_paths=test_paths,
            timeout_seconds=timeout_seconds,
        )
