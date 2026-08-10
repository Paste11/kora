"""Safe subprocess execution for launching and supervising candidates.

Purpose
-------
Every place the supervisor needs to run another process (a candidate's
test suite, a candidate's own startup, a health-check script) goes
through this module, so the safety rules only need to be enforced once:
argument lists only, no shell strings, enforced timeouts, and reliable
process-tree termination on Windows.

Responsibilities
-----------------
- Launch a process from an explicit argument list (never a shell
  string) in a given working directory, with optional environment
  variable overrides.
- Enforce a timeout, escalating from graceful termination to a forced
  kill if the process does not exit in time.
- Capture stdout/stderr and the exit code into a structured result.
- Detect a "hanging" process (exceeded its timeout) as distinct from a
  process that exited with a nonzero code.

Inputs
------
An argument list, working directory, optional environment overrides,
and a timeout.

Outputs
-------
``ProcessResult`` describing exit code, stdout, stderr, duration, and
whether the process was killed for hanging.

Dependencies
------------
The standard library's ``subprocess`` module only.

Failure Modes
--------------
- ``command`` is empty -> ``ValueError`` before any process is
  started.
- ``working_directory`` does not exist -> ``FileNotFoundError``.
- The process exceeds its timeout -> it is terminated (SIGTERM,
  or on Windows ``Popen.terminate``) and, if it does not exit within
  ``graceful_termination_timeout_seconds``, forcefully killed
  (``Popen.kill``). The returned ``ProcessResult.timed_out`` is True in
  both cases.

Future Expansion
-----------------
- Streaming output instead of buffering it all in memory.
- Resource usage sampling (CPU/memory) while the process runs.
"""

from __future__ import annotations

import subprocess
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

from config.supervisor_config import ProcessConfig


@dataclass
class ProcessResult:
    """The structured outcome of running a subprocess to completion (or timeout)."""

    command: list[str]
    exit_code: int | None
    stdout: str
    stderr: str
    duration_seconds: float
    timed_out: bool

    @property
    def succeeded(self) -> bool:
        return not self.timed_out and self.exit_code == 0


class ProcessManager:
    """Runs subprocesses safely, with enforced timeouts and clean teardown."""

    def __init__(self, config: ProcessConfig | None = None) -> None:
        self.config = config or ProcessConfig()

    def run(
        self,
        command: Sequence[str],
        working_directory: Path,
        timeout_seconds: float | None = None,
        environment: dict[str, str] | None = None,
    ) -> ProcessResult:
        """Run ``command`` to completion or until it times out.

        ``command`` must be a sequence of plain arguments (e.g.
        ``["python", "-m", "pytest"]``). Shell strings are never
        accepted or interpreted; ``shell=True`` is never used.
        """

        command_list = list(command)

        if not command_list:
            raise ValueError("command must contain at least one argument.")

        working_directory = Path(working_directory)

        if not working_directory.exists():
            raise FileNotFoundError(
                f"working_directory does not exist: {working_directory}"
            )

        effective_timeout = (
            timeout_seconds
            if timeout_seconds is not None
            else self.config.startup_timeout_seconds
        )

        start_time = time.monotonic()

        process = subprocess.Popen(
            command_list,
            cwd=str(working_directory),
            env=environment,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            shell=False,
        )

        timed_out = False

        try:
            stdout, stderr = process.communicate(timeout=effective_timeout)
        except subprocess.TimeoutExpired:
            timed_out = True
            stdout, stderr = self._terminate_and_collect(process)

        duration_seconds = time.monotonic() - start_time

        return ProcessResult(
            command=command_list,
            exit_code=process.returncode,
            stdout=stdout or "",
            stderr=stderr or "",
            duration_seconds=duration_seconds,
            timed_out=timed_out,
        )

    def _terminate_and_collect(
        self,
        process: subprocess.Popen,
    ) -> tuple[str, str]:
        """Escalate from graceful termination to a forced kill."""

        process.terminate()

        try:
            return process.communicate(
                timeout=self.config.graceful_termination_timeout_seconds
            )
        except subprocess.TimeoutExpired:
            process.kill()
            return process.communicate()
