"""Unit tests for self_development.sandbox_test_runner."""

from __future__ import annotations

from pathlib import Path

import pytest

from self_development.sandbox_test_runner import SandboxTestRunner, WorkspaceContainmentError


def test_sandbox_runner_runs_a_passing_test(tmp_path: Path) -> None:
    workspace_root = tmp_path / "workspaces"
    workspace_directory = workspace_root / "workspace_1"
    workspace_directory.mkdir(parents=True)
    (workspace_directory / "test_sample.py").write_text(
        "def test_always_passes():\n    assert True\n",
        encoding="utf-8",
    )

    runner = SandboxTestRunner()
    result = runner.run(
        workspace_directory=workspace_directory,
        workspace_root=workspace_root,
        report_directory=tmp_path / "reports",
        timeout_seconds=60.0,
    )

    assert result.timed_out is False
    assert result.all_passed is True
    assert result.passed == 1


def test_sandbox_runner_reports_a_failing_test(tmp_path: Path) -> None:
    workspace_root = tmp_path / "workspaces"
    workspace_directory = workspace_root / "workspace_1"
    workspace_directory.mkdir(parents=True)
    (workspace_directory / "test_sample.py").write_text(
        "def test_always_fails():\n    assert False\n",
        encoding="utf-8",
    )

    runner = SandboxTestRunner()
    result = runner.run(
        workspace_directory=workspace_directory,
        workspace_root=workspace_root,
        report_directory=tmp_path / "reports",
        timeout_seconds=60.0,
    )

    assert result.all_passed is False
    assert result.failed == 1


def test_sandbox_runner_refuses_workspace_outside_root(tmp_path: Path) -> None:
    workspace_root = tmp_path / "workspaces"
    workspace_root.mkdir()
    outside_directory = tmp_path / "outside"
    outside_directory.mkdir()

    runner = SandboxTestRunner()

    with pytest.raises(WorkspaceContainmentError):
        runner.run(
            workspace_directory=outside_directory,
            workspace_root=workspace_root,
            report_directory=tmp_path / "reports",
        )
