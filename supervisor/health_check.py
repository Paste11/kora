"""Modular, dependency-injectable health-check framework.

Purpose
-------
Both the supervisor's own startup and candidate evaluation need to ask
"is everything actually okay?" in a consistent, structured way. This
module defines what a health check result looks like, how to run a
batch of them, and provides the standard set of checks Project Kora
needs (production checks and candidate-specific checks).

Responsibilities
-----------------
- Define ``HealthCheckResult`` (per-check outcome) and
  ``HealthCheckReport`` (an aggregate of many results).
- Run a list of ``HealthCheck`` definitions, uniformly timing each one
  and capturing any exception it raises instead of letting one bad
  check crash the whole run.
- Distinguish ``required`` checks (any failure fails the whole report)
  from ``advisory`` checks (failures are recorded but do not fail the
  report on their own).
- Provide factory functions for every standard check Project Kora
  needs, each accepting its dependencies as parameters so tests can
  substitute fakes/temporary paths without monkeypatching anything.

Inputs
------
A list of ``HealthCheck`` definitions (name, severity, a zero-argument
callable that returns a ``CheckOutcome``).

Outputs
-------
A ``HealthCheckReport`` with one ``HealthCheckResult`` per check and an
overall pass/fail verdict.

Dependencies
------------
Individual check factories may depend on ``brain``, ``memory``,
``knowledge``, ``core.audit_log``, and ``supervisor.process_manager``,
but the framework itself (``HealthCheckRunner``) depends on nothing but
the standard library.

Failure Modes
--------------
- A check's callable raising an exception is caught and turned into an
  ``ERROR`` status result; it never propagates out of the runner.

Future Expansion
-----------------
- Parallel execution of independent checks.
- Per-check configurable retries before declaring failure.
"""

from __future__ import annotations

import importlib
import shutil
import sqlite3
from dataclasses import dataclass, field
from datetime import datetime
from enum import Enum
from pathlib import Path
from typing import Any, Callable

from config.settings import TOKENIZER_FILE
from config.supervisor_config import HealthCheckConfig


class CheckStatus(str, Enum):
    PASSED = "passed"
    FAILED = "failed"
    ERROR = "error"


class CheckSeverity(str, Enum):
    REQUIRED = "required"
    ADVISORY = "advisory"


@dataclass
class CheckOutcome:
    """What a check callable returns before the runner wraps it in a result."""

    passed: bool
    message: str
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class HealthCheckResult:
    """The structured, timed outcome of running a single health check."""

    name: str
    status: CheckStatus
    severity: CheckSeverity
    message: str
    duration_seconds: float
    timestamp: str
    metadata: dict[str, Any]
    exception: str | None = None


@dataclass
class HealthCheck:
    """A named, runnable health check."""

    name: str
    severity: CheckSeverity
    run: Callable[[], CheckOutcome]


@dataclass
class HealthCheckReport:
    """An aggregate report over many health check results."""

    results: list[HealthCheckResult]
    generated_at: str

    @property
    def overall_passed(self) -> bool:
        return all(
            result.status == CheckStatus.PASSED
            for result in self.results
            if result.severity == CheckSeverity.REQUIRED
        )

    @property
    def failed_required_checks(self) -> list[HealthCheckResult]:
        return [
            result
            for result in self.results
            if result.severity == CheckSeverity.REQUIRED
            and result.status != CheckStatus.PASSED
        ]

    @property
    def failed_advisory_checks(self) -> list[HealthCheckResult]:
        return [
            result
            for result in self.results
            if result.severity == CheckSeverity.ADVISORY
            and result.status != CheckStatus.PASSED
        ]


class HealthCheckRunner:
    """Runs a batch of health checks and produces an aggregate report."""

    def run(self, checks: list[HealthCheck]) -> HealthCheckReport:
        results = [self._run_one(check) for check in checks]

        return HealthCheckReport(
            results=results,
            generated_at=datetime.now().isoformat(timespec="microseconds"),
        )

    @staticmethod
    def _run_one(check: HealthCheck) -> HealthCheckResult:
        import time

        start = time.monotonic()
        timestamp = datetime.now().isoformat(timespec="microseconds")

        try:
            outcome = check.run()
            duration = time.monotonic() - start

            return HealthCheckResult(
                name=check.name,
                status=CheckStatus.PASSED if outcome.passed else CheckStatus.FAILED,
                severity=check.severity,
                message=outcome.message,
                duration_seconds=duration,
                timestamp=timestamp,
                metadata=outcome.metadata,
            )
        except Exception as error:  # noqa: BLE001 - deliberately broad; a
            # misbehaving check must never crash the whole health run.
            duration = time.monotonic() - start

            return HealthCheckResult(
                name=check.name,
                status=CheckStatus.ERROR,
                severity=check.severity,
                message=f"Health check raised an exception: {error}",
                duration_seconds=duration,
                timestamp=timestamp,
                metadata={},
                exception=repr(error),
            )


# ---------------------------------------------------------------------------
# Standard production health checks.
# ---------------------------------------------------------------------------


def check_project_root_exists(project_root: Path) -> HealthCheck:
    def run() -> CheckOutcome:
        exists = Path(project_root).is_dir()
        return CheckOutcome(
            passed=exists,
            message=(
                f"Project root exists: {project_root}"
                if exists
                else f"Project root is missing: {project_root}"
            ),
            metadata={"project_root": str(project_root)},
        )

    return HealthCheck(
        name="project_root_exists",
        severity=CheckSeverity.REQUIRED,
        run=run,
    )


def check_checkpoint_exists(checkpoint_manager: Any) -> HealthCheck:
    def run() -> CheckOutcome:
        try:
            checkpoint_path = checkpoint_manager.latest_checkpoint()
        except FileNotFoundError:
            return CheckOutcome(
                passed=False,
                message="No trained checkpoint is available.",
            )

        return CheckOutcome(
            passed=True,
            message=f"Active checkpoint: {checkpoint_path.name}",
            metadata={"checkpoint": checkpoint_path.name},
        )

    return HealthCheck(
        name="checkpoint_exists",
        severity=CheckSeverity.ADVISORY,
        run=run,
    )


def check_tokenizer_loads(tokenizer_file: Path = TOKENIZER_FILE) -> HealthCheck:
    def run() -> CheckOutcome:
        from tokenizers import Tokenizer

        if not Path(tokenizer_file).exists():
            return CheckOutcome(
                passed=False,
                message=f"Tokenizer file is missing: {tokenizer_file}",
            )

        Tokenizer.from_file(str(tokenizer_file))

        return CheckOutcome(
            passed=True,
            message="Tokenizer loaded successfully.",
            metadata={"tokenizer_file": str(tokenizer_file)},
        )

    return HealthCheck(
        name="tokenizer_loads",
        severity=CheckSeverity.REQUIRED,
        run=run,
    )


def check_memory_database_opens(database_path: Path) -> HealthCheck:
    def run() -> CheckOutcome:
        from memory.database import MemoryDatabase

        database = MemoryDatabase(database_path=database_path)
        database.close()

        return CheckOutcome(
            passed=True,
            message="Memory database opened successfully.",
        )

    return HealthCheck(
        name="memory_database_opens",
        severity=CheckSeverity.REQUIRED,
        run=run,
    )


def check_knowledge_database_opens(database_path: Path) -> HealthCheck:
    def run() -> CheckOutcome:
        from knowledge.graph import KnowledgeGraph

        graph = KnowledgeGraph(database_path=database_path)
        graph.close()

        return CheckOutcome(
            passed=True,
            message="Knowledge database opened successfully.",
        )

    return HealthCheck(
        name="knowledge_database_opens",
        severity=CheckSeverity.REQUIRED,
        run=run,
    )


def check_audit_log_directory_writable(log_directory: Path) -> HealthCheck:
    def run() -> CheckOutcome:
        log_directory_path = Path(log_directory)
        log_directory_path.mkdir(parents=True, exist_ok=True)

        probe_file = log_directory_path / ".health_check_write_probe"

        try:
            probe_file.write_text("ok", encoding="utf-8")
            probe_file.unlink()
        except OSError as error:
            return CheckOutcome(
                passed=False,
                message=f"Audit log directory is not writable: {error}",
            )

        return CheckOutcome(
            passed=True,
            message="Audit log directory is writable.",
        )

    return HealthCheck(
        name="audit_log_directory_writable",
        severity=CheckSeverity.REQUIRED,
        run=run,
    )


def check_disk_space(
    path: Path,
    config: HealthCheckConfig | None = None,
) -> HealthCheck:
    resolved_config = config or HealthCheckConfig()

    def run() -> CheckOutcome:
        usage = shutil.disk_usage(Path(path))
        free_gb = usage.free / (1024**3)
        passed = free_gb >= resolved_config.minimum_free_disk_space_gb

        return CheckOutcome(
            passed=passed,
            message=(
                f"{free_gb:.2f} GB free "
                f"(minimum required: {resolved_config.minimum_free_disk_space_gb} GB)."
            ),
            metadata={"free_gb": free_gb},
        )

    return HealthCheck(
        name="disk_space_available",
        severity=CheckSeverity.REQUIRED,
        run=run,
    )


def check_external_drive_present(drive_path: Path | None) -> HealthCheck:
    def run() -> CheckOutcome:
        if drive_path is None:
            return CheckOutcome(
                passed=True,
                message="No external drive configured; check skipped.",
                metadata={"configured": False},
            )

        exists = Path(drive_path).exists()

        return CheckOutcome(
            passed=exists,
            message=(
                f"External drive present: {drive_path}"
                if exists
                else f"External drive not found: {drive_path}"
            ),
            metadata={"configured": True, "drive_path": str(drive_path)},
        )

    return HealthCheck(
        name="external_drive_present",
        severity=CheckSeverity.ADVISORY,
        run=run,
    )


def check_python_environment_usable() -> HealthCheck:
    def run() -> CheckOutcome:
        import sys

        return CheckOutcome(
            passed=True,
            message=f"Python {sys.version.split()[0]} is usable.",
            metadata={"python_version": sys.version},
        )

    return HealthCheck(
        name="python_environment_usable",
        severity=CheckSeverity.REQUIRED,
        run=run,
    )


def check_required_packages_import(package_names: list[str]) -> HealthCheck:
    def run() -> CheckOutcome:
        missing: list[str] = []

        for package_name in package_names:
            try:
                importlib.import_module(package_name)
            except ImportError:
                missing.append(package_name)

        return CheckOutcome(
            passed=not missing,
            message=(
                "All required packages import successfully."
                if not missing
                else f"Missing packages: {', '.join(missing)}"
            ),
            metadata={"checked": package_names, "missing": missing},
        )

    return HealthCheck(
        name="required_packages_import",
        severity=CheckSeverity.REQUIRED,
        run=run,
    )


def check_kora_core_instantiates(factory: Callable[[], Any]) -> HealthCheck:
    """``factory`` should construct and return a ``core.kora.Kora`` instance."""

    def run() -> CheckOutcome:
        instance = factory()

        try:
            instance.status()
        finally:
            if hasattr(instance, "shutdown"):
                instance.shutdown()

        return CheckOutcome(
            passed=True,
            message="Kora core instantiated and responded to status().",
        )

    return HealthCheck(
        name="kora_core_instantiates",
        severity=CheckSeverity.REQUIRED,
        run=run,
    )


def check_pytest_suite_executes(
    process_manager: Any,
    project_root: Path,
    config: HealthCheckConfig | None = None,
) -> HealthCheck:
    resolved_config = config or HealthCheckConfig()

    def run() -> CheckOutcome:
        result = process_manager.run(
            command=["python", "-m", "pytest", "-q"],
            working_directory=project_root,
            timeout_seconds=resolved_config.pytest_timeout_seconds,
        )

        return CheckOutcome(
            passed=result.succeeded,
            message=(
                "pytest suite passed."
                if result.succeeded
                else f"pytest suite failed (exit code {result.exit_code})."
            ),
            metadata={
                "exit_code": result.exit_code,
                "duration_seconds": result.duration_seconds,
                "timed_out": result.timed_out,
            },
        )

    return HealthCheck(
        name="pytest_suite_executes",
        severity=CheckSeverity.REQUIRED,
        run=run,
    )


# ---------------------------------------------------------------------------
# Candidate-specific health checks.
# ---------------------------------------------------------------------------


def check_candidate_process_exits_successfully(
    process_manager: Any,
    command: list[str],
    working_directory: Path,
    timeout_seconds: float,
) -> HealthCheck:
    def run() -> CheckOutcome:
        result = process_manager.run(
            command=command,
            working_directory=working_directory,
            timeout_seconds=timeout_seconds,
        )

        return CheckOutcome(
            passed=result.succeeded,
            message=(
                "Candidate process exited successfully."
                if result.succeeded
                else (
                    f"Candidate process failed "
                    f"(exit code {result.exit_code}, timed_out={result.timed_out})."
                )
            ),
            metadata={
                "exit_code": result.exit_code,
                "timed_out": result.timed_out,
                "stderr_tail": result.stderr[-500:],
            },
        )

    return HealthCheck(
        name="candidate_process_exits_successfully",
        severity=CheckSeverity.REQUIRED,
        run=run,
    )


def check_candidate_no_startup_crash(startup_result: Any) -> HealthCheck:
    """``startup_result`` is a ``ProcessResult`` from a prior candidate launch."""

    def run() -> CheckOutcome:
        crashed = startup_result.exit_code not in (0, None) or startup_result.timed_out

        return CheckOutcome(
            passed=not crashed,
            message=(
                "Candidate did not crash during startup."
                if not crashed
                else "Candidate crashed during startup."
            ),
            metadata={"exit_code": startup_result.exit_code},
        )

    return HealthCheck(
        name="candidate_no_startup_crash",
        severity=CheckSeverity.REQUIRED,
        run=run,
    )


def check_candidate_no_restart_loop(restart_count: int, maximum_restarts: int) -> HealthCheck:
    def run() -> CheckOutcome:
        in_loop = restart_count > maximum_restarts

        return CheckOutcome(
            passed=not in_loop,
            message=(
                f"Restart count ({restart_count}) is within limits."
                if not in_loop
                else f"Restart count ({restart_count}) exceeds the limit ({maximum_restarts})."
            ),
            metadata={"restart_count": restart_count, "maximum_restarts": maximum_restarts},
        )

    return HealthCheck(
        name="candidate_no_restart_loop",
        severity=CheckSeverity.REQUIRED,
        run=run,
    )


def check_candidate_chat_responds(kora_factory: Callable[[], Any]) -> HealthCheck:
    """``kora_factory`` should construct a candidate ``Kora`` instance to probe."""

    def run() -> CheckOutcome:
        instance = kora_factory()

        try:
            response = instance.chat("Hello, are you working?")
        finally:
            if hasattr(instance, "shutdown"):
                instance.shutdown()

        return CheckOutcome(
            passed=bool(response),
            message=(
                "Candidate responded to a chat prompt."
                if response
                else "Candidate produced an empty chat response."
            ),
        )

    return HealthCheck(
        name="candidate_chat_responds",
        severity=CheckSeverity.REQUIRED,
        run=run,
    )


def check_candidate_memory_round_trip(kora_factory: Callable[[], Any]) -> HealthCheck:
    def run() -> CheckOutcome:
        instance = kora_factory()

        try:
            instance.remember(
                subject="health_check_probe",
                content="Candidate memory round trip probe.",
            )
            recalled = instance.recall("health_check_probe")
        finally:
            if hasattr(instance, "shutdown"):
                instance.shutdown()

        return CheckOutcome(
            passed=len(recalled) > 0,
            message=(
                "Candidate can write and recall an isolated memory."
                if recalled
                else "Candidate failed to recall a memory it just wrote."
            ),
        )

    return HealthCheck(
        name="candidate_memory_round_trip",
        severity=CheckSeverity.REQUIRED,
        run=run,
    )


def check_candidate_mission_round_trip(kora_factory: Callable[[], Any]) -> HealthCheck:
    def run() -> CheckOutcome:
        instance = kora_factory()

        try:
            instance.register_ability(
                name="health_check_probe",
                handler=lambda payload: {"ok": True},
            )
            mission = instance.missions.create_mission(
                name="health_check_mission",
                module="health_check_probe",
                risk="low",
                requires_approval=False,
            )
            result = instance.missions.execute(mission.mission_id)
        finally:
            if hasattr(instance, "shutdown"):
                instance.shutdown()

        return CheckOutcome(
            passed=result == {"ok": True},
            message=(
                "Candidate can create and complete a low-risk mission."
                if result == {"ok": True}
                else "Candidate mission execution produced an unexpected result."
            ),
        )

    return HealthCheck(
        name="candidate_mission_round_trip",
        severity=CheckSeverity.REQUIRED,
        run=run,
    )
