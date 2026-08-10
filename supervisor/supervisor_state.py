"""Persistent supervisor state: the single source of truth for what
version of Kora is running, what is being evaluated, and whether it is
safe to act autonomously.

Purpose
-------
The supervisor must survive process restarts with its memory intact:
which version is in production, whether a candidate is mid-evaluation,
how many times startup has failed recently, and whether an operator
has engaged maintenance mode or an emergency stop. This module is the
single persisted record of all of that.

Responsibilities
-----------------
- Persist supervisor state to SQLite (a single logical row, since there
  is exactly one supervisor per Kora installation).
- Enforce that status transitions only follow an explicit, documented
  state machine; invalid transitions raise immediately rather than
  silently corrupting state.
- Provide typed accessors/mutators for every tracked field instead of
  ad-hoc dictionary access.

Inputs
------
Status transition requests and field updates (candidate id, rollback
reason, probation start time, feature toggles).

Outputs
-------
A ``SupervisorStateSnapshot`` describing the full current state.

Dependencies
------------
None beyond the standard library; deliberately has no dependency on
``core.audit_log`` so it can be constructed extremely early in the
supervisor's own startup sequence, before anything else exists. Callers
(``supervisor.supervisor.Supervisor``) are responsible for auditing
state transitions if they want them logged.

Failure Modes
--------------
- Requesting a transition not allowed by the state machine ->
  ``InvalidTransitionError``.

Future Expansion
-----------------
- Multi-instance supervisor state (currently assumes a single Kora
  installation per database file).
"""

from __future__ import annotations

import sqlite3
from dataclasses import dataclass
from datetime import datetime
from enum import Enum
from pathlib import Path
from typing import Any

from config.settings import SUPERVISOR_STATE_DATABASE_FILE

_SINGLETON_ROW_ID = 1


class SupervisorStatus(str, Enum):
    """The lifecycle states the supervisor itself can be in."""

    STARTING = "starting"
    HEALTHY = "healthy"
    DEGRADED = "degraded"
    RECOVERING = "recovering"
    PROBATION = "probation"
    FAILED = "failed"
    MAINTENANCE = "maintenance"
    STOPPED = "stopped"


# The state machine. Each status maps to the set of statuses it may
# transition into. This is intentionally conservative: anything not
# listed here is rejected.
_ALLOWED_TRANSITIONS: dict[SupervisorStatus, frozenset[SupervisorStatus]] = {
    SupervisorStatus.STARTING: frozenset(
        {
            SupervisorStatus.HEALTHY,
            SupervisorStatus.FAILED,
            SupervisorStatus.MAINTENANCE,
            SupervisorStatus.STOPPED,
        }
    ),
    SupervisorStatus.HEALTHY: frozenset(
        {
            SupervisorStatus.DEGRADED,
            SupervisorStatus.PROBATION,
            SupervisorStatus.RECOVERING,
            SupervisorStatus.MAINTENANCE,
            SupervisorStatus.STOPPED,
            SupervisorStatus.FAILED,
        }
    ),
    SupervisorStatus.DEGRADED: frozenset(
        {
            SupervisorStatus.RECOVERING,
            SupervisorStatus.HEALTHY,
            SupervisorStatus.FAILED,
            SupervisorStatus.MAINTENANCE,
            SupervisorStatus.STOPPED,
        }
    ),
    SupervisorStatus.RECOVERING: frozenset(
        {
            SupervisorStatus.HEALTHY,
            SupervisorStatus.FAILED,
            SupervisorStatus.MAINTENANCE,
            SupervisorStatus.STOPPED,
        }
    ),
    SupervisorStatus.PROBATION: frozenset(
        {
            SupervisorStatus.HEALTHY,
            SupervisorStatus.DEGRADED,
            SupervisorStatus.FAILED,
            SupervisorStatus.MAINTENANCE,
            SupervisorStatus.STOPPED,
        }
    ),
    SupervisorStatus.FAILED: frozenset(
        {
            SupervisorStatus.RECOVERING,
            SupervisorStatus.MAINTENANCE,
            SupervisorStatus.STOPPED,
        }
    ),
    SupervisorStatus.MAINTENANCE: frozenset(
        {
            SupervisorStatus.STARTING,
            SupervisorStatus.STOPPED,
        }
    ),
    SupervisorStatus.STOPPED: frozenset(
        {
            SupervisorStatus.STARTING,
        }
    ),
}


class InvalidTransitionError(RuntimeError):
    """Raised when a requested supervisor status transition is not allowed."""

    def __init__(self, current: SupervisorStatus, requested: SupervisorStatus) -> None:
        super().__init__(
            f"Cannot transition supervisor state from '{current.value}' "
            f"to '{requested.value}'."
        )
        self.current = current
        self.requested = requested


@dataclass
class SupervisorStateSnapshot:
    """A full, typed snapshot of persisted supervisor state."""

    status: SupervisorStatus
    active_production_version: str | None
    last_known_good_version: str | None
    current_candidate_version: str | None
    last_startup_time: str | None
    last_successful_health_check: str | None
    consecutive_startup_failures: int
    consecutive_candidate_failures: int
    last_rollback_reason: str | None
    last_promotion_time: str | None
    current_probation_candidate: str | None
    probation_start_time: str | None
    automatic_promotion_enabled: bool
    automatic_rollback_enabled: bool
    maintenance_mode: bool
    emergency_stop: bool


class SupervisorState:
    """SQLite-backed persistent supervisor state (single logical row)."""

    def __init__(self, database_path: Path = SUPERVISOR_STATE_DATABASE_FILE) -> None:
        self.database_path = Path(database_path)
        self.database_path.parent.mkdir(parents=True, exist_ok=True)

        self.connection = sqlite3.connect(self.database_path)
        self.connection.row_factory = sqlite3.Row

        self._create_table()
        self._ensure_row_exists()

    def _create_table(self) -> None:
        self.connection.execute(
            """
            CREATE TABLE IF NOT EXISTS supervisor_state (
                id INTEGER PRIMARY KEY,
                status TEXT NOT NULL,
                active_production_version TEXT,
                last_known_good_version TEXT,
                current_candidate_version TEXT,
                last_startup_time TEXT,
                last_successful_health_check TEXT,
                consecutive_startup_failures INTEGER NOT NULL DEFAULT 0,
                consecutive_candidate_failures INTEGER NOT NULL DEFAULT 0,
                last_rollback_reason TEXT,
                last_promotion_time TEXT,
                current_probation_candidate TEXT,
                probation_start_time TEXT,
                automatic_promotion_enabled INTEGER NOT NULL DEFAULT 0,
                automatic_rollback_enabled INTEGER NOT NULL DEFAULT 1,
                maintenance_mode INTEGER NOT NULL DEFAULT 0,
                emergency_stop INTEGER NOT NULL DEFAULT 0
            )
            """
        )
        self.connection.commit()

    def _ensure_row_exists(self) -> None:
        row = self.connection.execute(
            "SELECT id FROM supervisor_state WHERE id = ?",
            (_SINGLETON_ROW_ID,),
        ).fetchone()

        if row is None:
            self.connection.execute(
                """
                INSERT INTO supervisor_state (id, status)
                VALUES (?, ?)
                """,
                (_SINGLETON_ROW_ID, SupervisorStatus.STOPPED.value),
            )
            self.connection.commit()

    def snapshot(self) -> SupervisorStateSnapshot:
        row = self._fetch_row()
        return self._row_to_snapshot(row)

    def _fetch_row(self) -> sqlite3.Row:
        row = self.connection.execute(
            "SELECT * FROM supervisor_state WHERE id = ?",
            (_SINGLETON_ROW_ID,),
        ).fetchone()

        if row is None:
            raise RuntimeError("Supervisor state row is missing.")

        return row

    @staticmethod
    def _row_to_snapshot(row: sqlite3.Row) -> SupervisorStateSnapshot:
        data: dict[str, Any] = dict(row)

        return SupervisorStateSnapshot(
            status=SupervisorStatus(data["status"]),
            active_production_version=data["active_production_version"],
            last_known_good_version=data["last_known_good_version"],
            current_candidate_version=data["current_candidate_version"],
            last_startup_time=data["last_startup_time"],
            last_successful_health_check=data["last_successful_health_check"],
            consecutive_startup_failures=int(data["consecutive_startup_failures"]),
            consecutive_candidate_failures=int(data["consecutive_candidate_failures"]),
            last_rollback_reason=data["last_rollback_reason"],
            last_promotion_time=data["last_promotion_time"],
            current_probation_candidate=data["current_probation_candidate"],
            probation_start_time=data["probation_start_time"],
            automatic_promotion_enabled=bool(data["automatic_promotion_enabled"]),
            automatic_rollback_enabled=bool(data["automatic_rollback_enabled"]),
            maintenance_mode=bool(data["maintenance_mode"]),
            emergency_stop=bool(data["emergency_stop"]),
        )

    def transition(self, new_status: SupervisorStatus) -> SupervisorStateSnapshot:
        """Move to ``new_status``, validating it against the state machine."""

        current = self.snapshot().status
        allowed = _ALLOWED_TRANSITIONS.get(current, frozenset())

        if new_status != current and new_status not in allowed:
            raise InvalidTransitionError(current, new_status)

        self.connection.execute(
            "UPDATE supervisor_state SET status = ? WHERE id = ?",
            (new_status.value, _SINGLETON_ROW_ID),
        )
        self.connection.commit()

        return self.snapshot()

    def record_startup(self, timestamp: str | None = None) -> None:
        self.connection.execute(
            "UPDATE supervisor_state SET last_startup_time = ? WHERE id = ?",
            (timestamp or _now(), _SINGLETON_ROW_ID),
        )
        self.connection.commit()

    def record_successful_health_check(self, timestamp: str | None = None) -> None:
        self.connection.execute(
            """
            UPDATE supervisor_state
            SET last_successful_health_check = ?
            WHERE id = ?
            """,
            (timestamp or _now(), _SINGLETON_ROW_ID),
        )
        self.connection.commit()

    def increment_startup_failures(self) -> int:
        self.connection.execute(
            """
            UPDATE supervisor_state
            SET consecutive_startup_failures = consecutive_startup_failures + 1
            WHERE id = ?
            """,
            (_SINGLETON_ROW_ID,),
        )
        self.connection.commit()
        return self.snapshot().consecutive_startup_failures

    def reset_startup_failures(self) -> None:
        self.connection.execute(
            "UPDATE supervisor_state SET consecutive_startup_failures = 0 WHERE id = ?",
            (_SINGLETON_ROW_ID,),
        )
        self.connection.commit()

    def increment_candidate_failures(self) -> int:
        self.connection.execute(
            """
            UPDATE supervisor_state
            SET consecutive_candidate_failures = consecutive_candidate_failures + 1
            WHERE id = ?
            """,
            (_SINGLETON_ROW_ID,),
        )
        self.connection.commit()
        return self.snapshot().consecutive_candidate_failures

    def reset_candidate_failures(self) -> None:
        self.connection.execute(
            """
            UPDATE supervisor_state
            SET consecutive_candidate_failures = 0
            WHERE id = ?
            """,
            (_SINGLETON_ROW_ID,),
        )
        self.connection.commit()

    def set_active_production_version(self, version: str | None) -> None:
        self._set_field("active_production_version", version)

    def set_last_known_good_version(self, version: str | None) -> None:
        self._set_field("last_known_good_version", version)

    def set_current_candidate_version(self, version: str | None) -> None:
        self._set_field("current_candidate_version", version)

    def set_last_rollback_reason(self, reason: str | None) -> None:
        self._set_field("last_rollback_reason", reason)

    def record_promotion(self, timestamp: str | None = None) -> None:
        self._set_field("last_promotion_time", timestamp or _now())

    def begin_probation(self, candidate_version: str, timestamp: str | None = None) -> None:
        self._set_field("current_probation_candidate", candidate_version)
        self._set_field("probation_start_time", timestamp or _now())

    def end_probation(self) -> None:
        self._set_field("current_probation_candidate", None)
        self._set_field("probation_start_time", None)

    def set_automatic_promotion_enabled(self, enabled: bool) -> None:
        self._set_field("automatic_promotion_enabled", int(enabled))

    def set_automatic_rollback_enabled(self, enabled: bool) -> None:
        self._set_field("automatic_rollback_enabled", int(enabled))

    def set_maintenance_mode(self, enabled: bool) -> None:
        self._set_field("maintenance_mode", int(enabled))

    def set_emergency_stop(self, enabled: bool) -> None:
        self._set_field("emergency_stop", int(enabled))

    def _set_field(self, column: str, value: Any) -> None:
        self.connection.execute(
            f"UPDATE supervisor_state SET {column} = ? WHERE id = ?",
            (value, _SINGLETON_ROW_ID),
        )
        self.connection.commit()

    def close(self) -> None:
        self.connection.close()


def _now() -> str:
    return datetime.now().isoformat(timespec="microseconds")
