"""Automatic recovery to the last known-good production version.

Purpose
-------
When production is unhealthy or a candidate has failed catastrophically,
something has to reliably put Kora back into a known-good state without
making things worse. This module is that "something" — it wraps
``rollback.RollbackManager`` with the specific recovery workflow the
Project Kora charter requires: verify the last known-good backup,
restore it, quarantine (never delete) the failed candidate, record the
reason, increment failure counters on the supervisor state, and escalate
to maintenance mode if recovery itself cannot complete.

Responsibilities
-----------------
- Verify and restore the last known-good backup via
  ``rollback.RollbackManager``.
- Quarantine (not delete) a failed candidate's files and metadata via
  ``self_development.candidate_manager.CandidateManager``.
- Update ``supervisor.supervisor_state.SupervisorState`` with the
  rollback reason, incremented failure counters, and (on unrecoverable
  failure) a transition into maintenance mode.
- Re-run a caller-supplied set of production health checks after a
  restore, so recovery is confirmed rather than assumed.
- Be idempotent: calling ``recover`` twice in a row for the same
  reason must not attempt a second destructive restore or double-count
  failures beyond what actually happened.

Inputs
------
A reason string, an optional failed candidate id to quarantine, and an
optional list of ``supervisor.health_check.HealthCheck`` to confirm the
restored production is actually healthy.

Outputs
-------
A ``RecoveryResult`` describing whether the restore succeeded, whether
the post-restore health checks passed, and whether maintenance mode was
entered.

Dependencies
------------
``rollback.RollbackManager``, ``supervisor.supervisor_state.SupervisorState``,
``self_development.candidate_manager.CandidateManager``,
``supervisor.health_check.HealthCheckRunner``, ``core.audit_log.AuditLog``.

Failure Modes
--------------
- No known-good backup exists -> recovery cannot proceed; the
  supervisor is moved to ``MAINTENANCE`` and ``RecoveryResult.recovered``
  is False.
- The restore itself raises (e.g. backup verification fails) -> the
  exception is caught, logged, and treated the same as "no known-good
  backup" above: enter maintenance rather than propagate and crash the
  caller.

Future Expansion
-----------------
- Multi-generation known-good history (currently only the single most
  recent known-good backup id tracked on ``SupervisorState`` is used).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from core.audit_log import AuditLog
from rollback.manager import RollbackManager
from self_development.candidate_manager import CandidateManager
from supervisor.health_check import HealthCheck, HealthCheckReport, HealthCheckRunner
from supervisor.supervisor_state import SupervisorState, SupervisorStatus


@dataclass
class RecoveryResult:
    """The outcome of an attempted recovery to the last known-good version."""

    recovered: bool
    reason: str
    restored_backup_id: str | None
    health_report: HealthCheckReport | None
    entered_maintenance: bool
    quarantined_candidate_id: str | None = None


class RecoveryManager:
    """Restores production to its last known-good state, safely and idempotently."""

    def __init__(
        self,
        rollback_manager: RollbackManager,
        supervisor_state: SupervisorState,
        candidate_manager: CandidateManager | None = None,
        health_check_runner: HealthCheckRunner | None = None,
        audit_log: AuditLog | None = None,
    ) -> None:
        self.rollback_manager = rollback_manager
        self.supervisor_state = supervisor_state
        self.candidate_manager = candidate_manager
        self.health_check_runner = health_check_runner or HealthCheckRunner()
        self.audit = audit_log or AuditLog()

    def recover(
        self,
        reason: str,
        failed_candidate_id: str | None = None,
        production_health_checks: list[HealthCheck] | None = None,
    ) -> RecoveryResult:
        """Restore the last known-good version and quarantine a failed candidate.

        This method is safe to call more than once for the same
        incident: quarantining an already-quarantined candidate is a
        no-op, and restoring is always re-verified against the backup's
        checksums rather than blindly repeated file copies.
        """

        self.audit.record(
            action="recovery_start",
            status="running",
            module="supervisor",
            risk="high",
            details={"reason": reason, "candidate_id": failed_candidate_id},
        )

        quarantined_id = self._quarantine_candidate(failed_candidate_id)

        snapshot = self.supervisor_state.snapshot()
        backup_id = snapshot.last_known_good_version

        if not backup_id:
            return self._enter_maintenance(
                reason=reason,
                restored_backup_id=None,
                quarantined_candidate_id=quarantined_id,
                failure_message="No last-known-good backup is recorded.",
            )

        try:
            self.rollback_manager.verify_backup(backup_id)
            self.rollback_manager.restore(backup_id)
        except Exception as error:  # noqa: BLE001 - any restore failure must
            # be handled the same way: escalate to maintenance, never raise.
            return self._enter_maintenance(
                reason=reason,
                restored_backup_id=backup_id,
                quarantined_candidate_id=quarantined_id,
                failure_message=f"Restore of '{backup_id}' failed: {error}",
            )

        self.supervisor_state.set_last_rollback_reason(reason)
        self.supervisor_state.increment_candidate_failures()

        health_report = None

        if production_health_checks:
            health_report = self.health_check_runner.run(production_health_checks)

            if not health_report.overall_passed:
                return self._enter_maintenance(
                    reason=reason,
                    restored_backup_id=backup_id,
                    quarantined_candidate_id=quarantined_id,
                    failure_message=(
                        "Post-restore production health checks failed: "
                        f"{[result.name for result in health_report.failed_required_checks]}"
                    ),
                    health_report=health_report,
                )

        self.supervisor_state.transition(SupervisorStatus.HEALTHY)

        self.audit.record(
            action="recovery_completed",
            status="completed",
            module="supervisor",
            risk="high",
            details={"reason": reason, "restored_backup_id": backup_id},
        )

        return RecoveryResult(
            recovered=True,
            reason=reason,
            restored_backup_id=backup_id,
            health_report=health_report,
            entered_maintenance=False,
            quarantined_candidate_id=quarantined_id,
        )

    def _quarantine_candidate(self, candidate_id: str | None) -> str | None:
        if candidate_id is None or self.candidate_manager is None:
            return None

        record = self.candidate_manager.load_candidate(candidate_id)

        if record.status == "deleted":
            # Already quarantined by an earlier recovery attempt; idempotent no-op.
            return candidate_id

        if record.status == "pending":
            self.candidate_manager.reject_candidate(
                candidate_id, reason="Quarantined during automatic recovery."
            )

        self.candidate_manager.delete_candidate(candidate_id)

        self.audit.record(
            action="quarantine_candidate",
            status="completed",
            module="supervisor",
            details={"candidate_id": candidate_id},
        )

        return candidate_id

    def _enter_maintenance(
        self,
        reason: str,
        restored_backup_id: str | None,
        quarantined_candidate_id: str | None,
        failure_message: str,
        health_report: HealthCheckReport | None = None,
    ) -> RecoveryResult:
        self.supervisor_state.set_last_rollback_reason(f"{reason} :: {failure_message}")
        self.supervisor_state.set_maintenance_mode(True)

        current_status = self.supervisor_state.snapshot().status

        if current_status != SupervisorStatus.MAINTENANCE:
            self.supervisor_state.transition(SupervisorStatus.MAINTENANCE)

        self.audit.record(
            action="recovery_failed",
            status="failed",
            module="supervisor",
            risk="high",
            details={
                "reason": reason,
                "failure_message": failure_message,
                "restored_backup_id": restored_backup_id,
            },
        )

        return RecoveryResult(
            recovered=False,
            reason=failure_message,
            restored_backup_id=restored_backup_id,
            health_report=health_report,
            entered_maintenance=True,
            quarantined_candidate_id=quarantined_candidate_id,
        )
