"""Post-promotion probation monitoring.

Purpose
-------
Passing evaluation is not the end of the story: a freshly-promoted
candidate must keep behaving for a configured probation window
(``config.supervisor_config.ProbationConfig``) before it is trusted as
fully "production" rather than "on watch." This module tracks that
window and decides, at any point in time, whether probation should
continue, has been satisfied, or has failed.

Responsibilities
-----------------
- Track when probation started for a given candidate.
- Accept crash/restart observations during probation.
- Decide, given the current time, whether probation is: still running,
  satisfied (duration elapsed with acceptable crash/restart counts), or
  failed (crash/restart counts exceeded their configured maximum, which
  fails immediately rather than waiting out the clock).
- Be independently testable without real wall-clock waiting: the
  current time is always obtained through an injectable clock callable.

Inputs
------
A candidate id/version, crash/restart observations as they occur, and
(when asked to check) the current time.

Outputs
-------
A ``ProbationStatus`` (``RUNNING``, ``SATISFIED``, ``FAILED``) plus a
human-readable reason.

Dependencies
------------
``core.audit_log.AuditLog``,
``config.supervisor_config.ProbationConfig``.

Failure Modes
--------------
- Checking status for a candidate that was never started with
  ``begin`` -> ``KeyError``.

Future Expansion
-----------------
- Persisting probation state to SQLite so it survives a supervisor
  restart mid-probation (currently in-memory only, matching the
  "monitor," not "durable record," scope of this module; the durable
  probation candidate/start-time fields already live in
  ``supervisor.supervisor_state.SupervisorState`` for that purpose).
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from enum import Enum
from typing import Callable

from config.supervisor_config import ProbationConfig
from core.audit_log import AuditLog


class ProbationStatus(str, Enum):
    """Where a candidate's probation period currently stands."""

    RUNNING = "RUNNING"
    SATISFIED = "SATISFIED"
    FAILED = "FAILED"


@dataclass
class ProbationRecord:
    """In-memory tracking of one candidate's probation window."""

    candidate_id: str
    started_at: float
    crash_count: int = 0
    restart_count: int = 0


@dataclass
class ProbationCheckResult:
    """The outcome of checking a candidate's probation status right now."""

    status: ProbationStatus
    reason: str
    elapsed_seconds: float


class ProbationMonitor:
    """Tracks and evaluates post-promotion probation windows."""

    def __init__(
        self,
        config: ProbationConfig | None = None,
        audit_log: AuditLog | None = None,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self.config = config or ProbationConfig()
        self.audit = audit_log or AuditLog()
        self.clock = clock
        self._records: dict[str, ProbationRecord] = {}

    def begin(self, candidate_id: str) -> ProbationRecord:
        """Start (or restart) probation tracking for ``candidate_id``."""

        record = ProbationRecord(candidate_id=candidate_id, started_at=self.clock())
        self._records[candidate_id] = record

        self.audit.record(
            action="begin_probation",
            status="running",
            module="promotion.probation_monitor",
            details={"candidate_id": candidate_id},
        )

        return record

    def record_crash(self, candidate_id: str) -> ProbationRecord:
        record = self._get_record(candidate_id)
        record.crash_count += 1

        self.audit.record(
            action="probation_crash_observed",
            status="observed",
            module="promotion.probation_monitor",
            risk="high",
            details={"candidate_id": candidate_id, "crash_count": record.crash_count},
        )

        return record

    def record_restart(self, candidate_id: str) -> ProbationRecord:
        record = self._get_record(candidate_id)
        record.restart_count += 1

        self.audit.record(
            action="probation_restart_observed",
            status="observed",
            module="promotion.probation_monitor",
            risk="medium",
            details={
                "candidate_id": candidate_id,
                "restart_count": record.restart_count,
            },
        )

        return record

    def check(self, candidate_id: str) -> ProbationCheckResult:
        """Decide whether probation is still running, satisfied, or failed."""

        record = self._get_record(candidate_id)
        elapsed_seconds = self.clock() - record.started_at

        if record.crash_count > self.config.maximum_crash_count:
            return self._finalize(
                candidate_id,
                ProbationStatus.FAILED,
                f"Crash count {record.crash_count} exceeded the maximum "
                f"allowed {self.config.maximum_crash_count}.",
                elapsed_seconds,
            )

        if record.restart_count > self.config.maximum_restart_count:
            return self._finalize(
                candidate_id,
                ProbationStatus.FAILED,
                f"Restart count {record.restart_count} exceeded the maximum "
                f"allowed {self.config.maximum_restart_count}.",
                elapsed_seconds,
            )

        if elapsed_seconds < self.config.probation_duration_seconds:
            return ProbationCheckResult(
                status=ProbationStatus.RUNNING,
                reason=(
                    f"{elapsed_seconds:.0f}s elapsed of "
                    f"{self.config.probation_duration_seconds:.0f}s required."
                ),
                elapsed_seconds=elapsed_seconds,
            )

        return self._finalize(
            candidate_id,
            ProbationStatus.SATISFIED,
            f"Probation duration of {self.config.probation_duration_seconds:.0f}s "
            f"elapsed with {record.crash_count} crash(es) and "
            f"{record.restart_count} restart(s), within limits.",
            elapsed_seconds,
        )

    def end(self, candidate_id: str) -> None:
        """Stop tracking a candidate (probation concluded, one way or another)."""

        self._records.pop(candidate_id, None)

    def _finalize(
        self,
        candidate_id: str,
        status: ProbationStatus,
        reason: str,
        elapsed_seconds: float,
    ) -> ProbationCheckResult:
        self.audit.record(
            action="probation_check",
            status=status.value,
            module="promotion.probation_monitor",
            risk="high" if status == ProbationStatus.FAILED else "low",
            details={"candidate_id": candidate_id, "reason": reason},
        )

        return ProbationCheckResult(
            status=status, reason=reason, elapsed_seconds=elapsed_seconds
        )

    def _get_record(self, candidate_id: str) -> ProbationRecord:
        try:
            return self._records[candidate_id]
        except KeyError as error:
            raise KeyError(
                f"No probation has been started for candidate: {candidate_id}"
            ) from error
