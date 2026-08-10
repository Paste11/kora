"""Unit tests for supervisor.process_manager.ProcessManager."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

from config.supervisor_config import ProcessConfig
from supervisor.process_manager import ProcessManager


@pytest.fixture
def manager() -> ProcessManager:
    return ProcessManager(
        config=ProcessConfig(graceful_termination_timeout_seconds=1.0)
    )


def test_run_captures_stdout_and_exit_code(manager: ProcessManager, tmp_path: Path) -> None:
    result = manager.run(
        command=[sys.executable, "-c", "print('hello kora')"],
        working_directory=tmp_path,
        timeout_seconds=10,
    )

    assert result.exit_code == 0
    assert "hello kora" in result.stdout
    assert result.succeeded is True
    assert result.timed_out is False


def test_run_captures_nonzero_exit_code(manager: ProcessManager, tmp_path: Path) -> None:
    result = manager.run(
        command=[sys.executable, "-c", "import sys; sys.exit(3)"],
        working_directory=tmp_path,
        timeout_seconds=10,
    )

    assert result.exit_code == 3
    assert result.succeeded is False


def test_run_captures_stderr(manager: ProcessManager, tmp_path: Path) -> None:
    result = manager.run(
        command=[
            sys.executable,
            "-c",
            "import sys; sys.stderr.write('boom'); sys.exit(1)",
        ],
        working_directory=tmp_path,
        timeout_seconds=10,
    )

    assert "boom" in result.stderr
    assert result.exit_code == 1


def test_run_times_out_and_kills_hanging_process(
    manager: ProcessManager, tmp_path: Path
) -> None:
    result = manager.run(
        command=[sys.executable, "-c", "import time; time.sleep(30)"],
        working_directory=tmp_path,
        timeout_seconds=1,
    )

    assert result.timed_out is True
    assert result.succeeded is False


def test_run_rejects_empty_command(manager: ProcessManager, tmp_path: Path) -> None:
    with pytest.raises(ValueError):
        manager.run(command=[], working_directory=tmp_path)


def test_run_rejects_missing_working_directory(manager: ProcessManager, tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        manager.run(
            command=[sys.executable, "-c", "print('hi')"],
            working_directory=tmp_path / "does_not_exist",
        )


def test_run_supports_environment_overrides(manager: ProcessManager, tmp_path: Path) -> None:
    result = manager.run(
        command=[
            sys.executable,
            "-c",
            "import os; print(os.environ.get('KORA_TEST_VAR', 'missing'))",
        ],
        working_directory=tmp_path,
        timeout_seconds=10,
        environment={"KORA_TEST_VAR": "present"},
    )

    assert "present" in result.stdout
