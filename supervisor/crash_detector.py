"""Crash and instability detection with configurable thresholds.

Purpose
-------
Deciding "should we retry, reject, roll back, or give up" needs
consistent rules driven by one configuration object rather than magic
numbers scattered through the supervisor. This module tracks the raw
signals (exit codes, exceptions, timeouts, missing heartbeats, restart
frequency, corrupt state, failed integrity checks) and turns them into
one of four verdicts.

Responsibilities
-----------------
- Record process-exit, timeout, heartbeat, and integrity-check events
  for a candidate or for production.
- Apply ``CrashDetectorConfig`` thresholds to decide whether the
  subject should retry, be rejected, trigger a rollback, or force
  Kora into maintenance mode.
- Track restart frequency within a rolling time window using an
  injectable clock, so tests never need real ``time.sleep``.

Inputs
------
Structured events (exit codes, exceptions, timeouts, heartbeats,
integrity results) reported by callers as they happen.

Outputs
-------
A ``CrashVerdict`` describing the recommended action and the reason.

Dependencies
------------
``config.supervisor_config.CrashDetectorConfig`` only; no filesystem
or subprocess access, which keeps this module trivially unit
testable.

Failure Modes
--------------
This module raises nothing itself; it only classifies data it is
given. Malformed input (e.g. a negative restart count) is treated
conservatively (recorded as-is, thresholds still applied).

Future Expansion
-----------------
- Weighted severity scoring instead of simple threshold counting.
- Per-failure-type independent windows.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Callable

from config.supervisor_config import CrashDetectorConfig


class CrashAction(str, Enum):
    RETRY = "retry"
    REJECT_CANDIDATE = "reject_candidate"
    ROLLBACK_PRODUCTION = "rollback_production"
    ENTER_MAINTENANCE = "enter_maintenance"
    CONTINUE = "continue"


@dataclass
class CrashVerdict:
    """The crash detector's recommendation and why it reached it."""

    action: CrashAction
    reason: str


@dataclass
class _FailureRecord:
    timestamp: float
    kind: str


@dataclass
class CrashDetector:
    """Tracks failure signals and turns them into a recommended action."""

    config: CrashDetectorConfig = field(default_factory=CrashDetectorConfig)
    clock: Callable[[], float] = field(default=None)  # type: ignore[assignment]

    startup_attempts: int = field(default=0, init=False)
    restart_events: list[float] = field(default_factory=list, init=False)
    failure_events: list[_FailureRecord] = field(default_factory=list, init=False)
    last_heartbeat: float | None = field(default=None, init=False)
    is_production: bool = field(default=False)

    def __post_init__(self) -> None:
        if self.clock is None:
            import time

            self.clock = time.monotonic

    def record_startup_attempt(self) -> None:
        self.startup_attempts += 1

    def reset_startup_attempts(self) -> None:
        self.startup_attempts = 0

    def record_exit(self, exit_code: int | None) -> None:
        if exit_code not in (0, None):
            self.failure_events.append(
                _FailureRecord(timestamp=self.clock(), kind="nonzero_exit")
            )

    def record_timeout(self) -> None:
        self.failure_events.append(
            _FailureRecord(timestamp=self.clock(), kind="timeout")
        )

    def record_exception(self) -> None:
        self.failure_events.append(
            _FailureRecord(timestamp=self.clock(), kind="exception")
        )

    def record_corrupt_state(self) -> None:
        self.failure_events.append(
            _FailureRecord(timestamp=self.clock(), kind="corrupt_state")
        )

    def record_failed_integrity_check(self) -> None:
        self.failure_events.append(
            _FailureRecord(timestamp=self.clock(), kind="failed_integrity_check")
        )

    def record_restart(self) -> None:
        self.restart_events.append(self.clock())

    def record_heartbeat(self) -> None:
        self.last_heartbeat = self.clock()

    def _failures_in_window(self) -> int:
        cutoff = self.clock() - self.config.failure_window_seconds
        return sum(1 for event in self.failure_events if event.timestamp >= cutoff)

    def _restarts_in_last_day(self) -> int:
        cutoff = self.clock() - 86400.0
        return sum(1 for timestamp in self.restart_events if timestamp >= cutoff)

    def heartbeat_missing(self) -> bool:
        if self.last_heartbeat is None:
            return False

        return (self.clock() - self.last_heartbeat) > self.config.heartbeat_timeout_seconds

    def evaluate(self) -> CrashVerdict:
        """Apply configured thresholds to the recorded signals and recommend an action."""

        if self._restarts_in_last_day() > self.config.maximum_automatic_restarts_per_day:
            return CrashVerdict(
                action=CrashAction.ENTER_MAINTENANCE,
                reason=(
                    f"Restart count in the last 24 hours "
                    f"({self._restarts_in_last_day()}) exceeds the configured "
                    f"maximum ({self.config.maximum_automatic_restarts_per_day})."
                ),
            )

        failures_in_window = self._failures_in_window()

        if failures_in_window > self.config.maximum_failures_in_window:
            action = (
                CrashAction.ROLLBACK_PRODUCTION
                if self.is_production
                else CrashAction.REJECT_CANDIDATE
            )
            return CrashVerdict(
                action=action,
                reason=(
                    f"{failures_in_window} failures occurred within the "
                    f"{self.config.failure_window_seconds}-second window, "
                    f"exceeding the maximum of {self.config.maximum_failures_in_window}."
                ),
            )

        if self.heartbeat_missing():
            action = (
                CrashAction.ROLLBACK_PRODUCTION
                if self.is_production
                else CrashAction.REJECT_CANDIDATE
            )
            return CrashVerdict(
                action=action,
                reason="Heartbeat has not been received within the configured timeout.",
            )

        if self.startup_attempts > self.config.maximum_startup_retries:
            action = (
                CrashAction.ROLLBACK_PRODUCTION
                if self.is_production
                else CrashAction.REJECT_CANDIDATE
            )
            return CrashVerdict(
                action=action,
                reason=(
                    f"Startup attempts ({self.startup_attempts}) exceeded the "
                    f"maximum retries ({self.config.maximum_startup_retries})."
                ),
            )

        if failures_in_window and self.startup_attempts <= self.config.maximum_startup_retries:
            return CrashVerdict(
                action=CrashAction.RETRY,
                reason="A failure occurred, but retries remain available.",
            )

        return CrashVerdict(
            action=CrashAction.CONTINUE,
            reason="No thresholds have been exceeded.",
        )
