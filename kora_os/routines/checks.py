"""The checks Kora runs on a timer, and the runner that drives them.

Design rule: a check observes and reports. It never fixes. Ella chose
"confirm before acting", and a background loop is exactly where silent
action would be least visible - so the loop is deliberately powerless.
When a check finds something actionable it returns a ``suggestion``, and
the GUI turns that into a card Ella can act on.
"""

from __future__ import annotations

import asyncio
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from enum import Enum
from typing import Any

from core.audit_log import AuditLog
from kora_os.settings import (
    LOW_DISK_CRITICAL_GB,
    LOW_DISK_WARNING_GB,
    ROUTINE_INTERVAL_SECONDS,
    STORAGE_DRIVE,
)


class Severity(str, Enum):
    OK = "ok"
    INFO = "info"
    WARNING = "warning"
    CRITICAL = "critical"


@dataclass
class CheckResult:
    """What one check observed."""

    name: str
    severity: Severity
    headline: str
    detail: dict[str, Any] = field(default_factory=dict)

    #: A capability call Ella could approve to address this, if any.
    #: Presented as a suggestion - never executed by the runner.
    suggestion: dict[str, Any] | None = None

    checked_at: str = field(
        default_factory=lambda: time.strftime("%Y-%m-%dT%H:%M:%S")
    )

    def as_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "severity": self.severity.value,
            "headline": self.headline,
            "detail": self.detail,
            "suggestion": self.suggestion,
            "checked_at": self.checked_at,
        }


def check_system_drive_space() -> CheckResult:
    """Warn before C: fills up. This machine runs close to the line."""

    import psutil

    usage = psutil.disk_usage("C:\\")
    free_gb = round(usage.free / 1024**3, 1)

    if free_gb <= LOW_DISK_CRITICAL_GB:
        severity = Severity.CRITICAL
        headline = f"C: is critically low - {free_gb} GB free"
    elif free_gb <= LOW_DISK_WARNING_GB:
        severity = Severity.WARNING
        headline = f"C: is running low - {free_gb} GB free"
    else:
        severity = Severity.OK
        headline = f"C: has {free_gb} GB free"

    suggestion = None

    if severity is not Severity.OK:
        suggestion = {
            "capability": "scan_reclaimable_space",
            "arguments": {},
            "why": "Find data that could move to the storage drive to free space.",
        }

    return CheckResult(
        name="system_drive_space",
        severity=severity,
        headline=headline,
        detail={
            "free_gb": free_gb,
            "total_gb": round(usage.total / 1024**3, 1),
            "percent_used": usage.percent,
        },
        suggestion=suggestion,
    )


def check_storage_drive() -> CheckResult:
    """Track the storage drive, which is on a cable known to drop out."""

    from kora_os.capabilities.storage import record_drive_observation

    status = record_drive_observation()

    if not status["present"]:
        return CheckResult(
            name="storage_drive",
            severity=Severity.WARNING,
            headline=f"{STORAGE_DRIVE} is disconnected",
            detail=status,
            suggestion={
                "capability": None,
                "arguments": {},
                "why": (
                    "Reseat the cable. Files on that drive are unreachable until it "
                    "reconnects - they are not lost."
                ),
            },
        )

    disconnects = status.get("disconnect_count", 0)

    if disconnects >= 5:
        return CheckResult(
            name="storage_drive",
            severity=Severity.INFO,
            headline=(
                f"{STORAGE_DRIVE} is connected, but has dropped {disconnects} times"
            ),
            detail=status,
            suggestion={
                "capability": None,
                "arguments": {},
                "why": (
                    "That many drops points at the cable rather than the drive. "
                    "Replacing it is cheap and removes the whole failure mode."
                ),
            },
        )

    return CheckResult(
        name="storage_drive",
        severity=Severity.OK,
        headline=f"{STORAGE_DRIVE} is connected",
        detail=status,
    )


def check_memory_pressure() -> CheckResult:
    """Flag when RAM is tight enough to explain the machine feeling slow."""

    import psutil

    memory = psutil.virtual_memory()

    if memory.percent >= 90:
        severity = Severity.WARNING
        headline = f"Memory is nearly full - {memory.percent}% used"
    elif memory.percent >= 75:
        severity = Severity.INFO
        headline = f"Memory is busy - {memory.percent}% used"
    else:
        severity = Severity.OK
        headline = f"Memory at {memory.percent}%"

    return CheckResult(
        name="memory_pressure",
        severity=severity,
        headline=headline,
        detail={
            "percent_used": memory.percent,
            "available_gb": round(memory.available / 1024**3, 1),
        },
        suggestion=(
            {
                "capability": "list_processes",
                "arguments": {"limit": 10},
                "why": "See what is holding the memory.",
            }
            if severity is not Severity.OK
            else None
        ),
    )


def check_removable_drives() -> CheckResult:
    """Notice drives appearing and disappearing, including USB sticks."""

    import psutil

    mounted = []

    for partition in psutil.disk_partitions(all=False):
        try:
            usage = psutil.disk_usage(partition.mountpoint)
        except (PermissionError, OSError):
            continue

        mounted.append({
            "mount": partition.mountpoint,
            "free_gb": round(usage.free / 1024**3, 1),
            "removable": "removable" in partition.opts.lower(),
        })

    return CheckResult(
        name="drives",
        severity=Severity.OK,
        headline=f"{len(mounted)} drive(s) mounted",
        detail={"drives": mounted},
    )


def build_default_checks() -> list[Callable[[], CheckResult]]:
    """The checks Kora runs out of the box on this machine."""

    return [
        check_system_drive_space,
        check_storage_drive,
        check_memory_pressure,
        check_removable_drives,
    ]


class RoutineRunner:
    """Runs the checks on an interval and pushes results to listeners."""

    def __init__(
        self,
        checks: list[Callable[[], CheckResult]] | None = None,
        interval_seconds: int = ROUTINE_INTERVAL_SECONDS,
        audit: AuditLog | None = None,
    ) -> None:
        self.checks = checks if checks is not None else build_default_checks()
        self.interval_seconds = interval_seconds
        self.audit = audit or AuditLog()

        self.last_results: list[CheckResult] = []
        self._listeners: list[Callable[[list[CheckResult]], Any]] = []
        self._task: asyncio.Task[None] | None = None

    def add_listener(self, listener: Callable[[list[CheckResult]], Any]) -> None:
        """Register a callback fired after each sweep (the GUI uses this)."""

        self._listeners.append(listener)

    async def run_once(self) -> list[CheckResult]:
        """Run every check once, in a thread so slow IO cannot stall the loop."""

        results: list[CheckResult] = []

        for check in self.checks:
            try:
                result = await asyncio.to_thread(check)
            except Exception as error:
                result = CheckResult(
                    name=getattr(check, "__name__", "unknown_check"),
                    severity=Severity.WARNING,
                    headline=f"Check failed: {type(error).__name__}",
                    detail={"error": str(error)},
                )

            results.append(result)

        self.last_results = results
        self._record(results)

        for listener in self._listeners:
            try:
                outcome = listener(results)

                if asyncio.iscoroutine(outcome):
                    await outcome
            except Exception:
                # A broken listener must not stop the routine loop.
                continue

        return results

    def _record(self, results: list[CheckResult]) -> None:
        """Log only what matters - an all-clear sweep every 5 minutes is noise."""

        notable = [
            result for result in results if result.severity is not Severity.OK
        ]

        if not notable:
            return

        self.audit.record(
            action="routine_check",
            status="observed",
            module="kora_os.routines",
            risk="low",
            details={"findings": [result.as_dict() for result in notable]},
        )

    async def _loop(self) -> None:
        while True:
            await self.run_once()
            await asyncio.sleep(self.interval_seconds)

    def start(self) -> None:
        if self._task is None or self._task.done():
            self._task = asyncio.create_task(self._loop())

    async def stop(self) -> None:
        if self._task is None:
            return

        self._task.cancel()

        try:
            await self._task
        except asyncio.CancelledError:
            pass

        self._task = None
