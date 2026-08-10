"""The supervisor coordinator: Project Kora's top-level safety loop.

Purpose
-------
``Supervisor`` is the single object other subsystems call into for
"is it safe to act, and what should happen next." It does not contain
evaluation or promotion business logic; it wires together the focused
services in this package (state, health checks, crash detection,
recovery) and optionally delegates to an injected evaluator/promotion
coordinator from the ``evaluation``/``promotion`` packages, which are
allowed to depend on ``supervisor`` but never vice versa.

Responsibilities
-----------------
- ``start()`` / ``stop()``: supervisor lifecycle, including the
  startup health-check gate.
- ``health_report()``: run the configured health checks and return the
  aggregate report.
- ``evaluate_candidate()`` / ``promote_candidate()`` /
  ``reject_candidate()``: thin delegation to an injected evaluator and
  promotion manager, recording the resulting state transition.
- ``begin_probation()`` / ``rollback()``: state transitions backed by
  ``SupervisorState`` plus (for rollback) ``RecoveryManager``.
- ``enter_maintenance()`` / ``clear_emergency_stop()``: operator
  overrides that always take precedence over automatic decisions.

Inputs
------
Dependency-injected instances of every collaborating service, plus
optional callables for evaluation/promotion (kept as ``Any``/duck-typed
so this module never needs to import ``evaluation`` or ``promotion``,
avoiding a circular dependency since those packages import from
``supervisor``).

Outputs
-------
``SupervisorStateSnapshot`` values and ``HealthCheckReport`` values;
every mutating call is also recorded to the audit log.

Dependencies
------------
``supervisor.supervisor_state``, ``supervisor.health_check``,
``supervisor.crash_detector``, ``supervisor.recovery_manager``,
``core.audit_log``.

Failure Modes
--------------
- Calling any lifecycle method while ``emergency_stop`` is set raises
  ``EmergencyStopActiveError`` — nothing proceeds until an operator
  explicitly clears it.
- Invalid state transitions propagate
  ``supervisor.supervisor_state.InvalidTransitionError`` unchanged.

Future Expansion
-----------------
- Scheduled/periodic health checks instead of only on-demand.
"""

from __future__ import annotations

from typing import Any, Callable

from core.audit_log import AuditLog
from supervisor.health_check import HealthCheck, HealthCheckReport, HealthCheckRunner
from supervisor.recovery_manager import RecoveryManager, RecoveryResult
from supervisor.supervisor_state import (
    SupervisorState,
    SupervisorStateSnapshot,
    SupervisorStatus,
)


class EmergencyStopActiveError(RuntimeError):
    """Raised when a lifecycle action is attempted while emergency stop is set."""

    def __init__(self) -> None:
        super().__init__(
            "Emergency stop is active. Clear it with clear_emergency_stop() "
            "before performing any supervisor action."
        )


class Supervisor:
    """Coordinates supervisor state, health checks, and recovery.

    Evaluation and promotion logic is never implemented here; it is
    delegated to the optional ``evaluator`` and ``promotion_manager``
    dependencies, which must expose ``evaluate(candidate_id)`` and
    ``promote(candidate_id)``/``reject(candidate_id, reason)``
    respectively. Both are duck-typed so this module has zero import
    dependency on the ``evaluation``/``promotion`` packages.
    """

    def __init__(
        self,
        state: SupervisorState,
        health_checks: Callable[[], list[HealthCheck]] | None = None,
        health_check_runner: HealthCheckRunner | None = None,
        recovery_manager: RecoveryManager | None = None,
        evaluator: Any = None,
        promotion_manager: Any = None,
        audit_log: AuditLog | None = None,
    ) -> None:
        self.state = state
        self._health_checks_factory = health_checks or (lambda: [])
        self.health_check_runner = health_check_runner or HealthCheckRunner()
        self.recovery_manager = recovery_manager
        self.evaluator = evaluator
        self.promotion_manager = promotion_manager
        self.audit = audit_log or AuditLog()

    def _guard_emergency_stop(self) -> None:
        if self.state.snapshot().emergency_stop:
            raise EmergencyStopActiveError()

    def start(self) -> SupervisorStateSnapshot:
        """Begin the supervisor's own startup sequence."""

        self._guard_emergency_stop()

        self.state.transition(SupervisorStatus.STARTING)
        self.state.record_startup()

        report = self.health_report()

        self.audit.record(
            action="supervisor_startup",
            status="completed" if report.overall_passed else "failed",
            module="supervisor",
            details={"overall_passed": report.overall_passed},
        )

        if not report.overall_passed:
            self.state.increment_startup_failures()
            return self.state.transition(SupervisorStatus.FAILED)

        self.state.reset_startup_failures()
        self.state.record_successful_health_check()
        return self.state.transition(SupervisorStatus.HEALTHY)

    def stop(self) -> SupervisorStateSnapshot:
        """Stop the supervisor cleanly."""

        self.audit.record(
            action="supervisor_stop",
            status="completed",
            module="supervisor",
        )
        return self.state.transition(SupervisorStatus.STOPPED)

    def health_report(self) -> HealthCheckReport:
        checks = self._health_checks_factory()
        report = self.health_check_runner.run(checks)

        self.audit.record(
            action="health_check",
            status="completed" if report.overall_passed else "failed",
            module="supervisor",
            details={
                "checked": [result.name for result in report.results],
                "failed_required": [
                    result.name for result in report.failed_required_checks
                ],
            },
        )

        return report

    def evaluate_candidate(self, candidate_id: str) -> Any:
        """Delegate candidate evaluation to the injected evaluator."""

        self._guard_emergency_stop()

        if self.evaluator is None:
            raise RuntimeError("No evaluator has been configured for this supervisor.")

        self.state.set_current_candidate_version(candidate_id)

        self.audit.record(
            action="evaluate_candidate",
            status="running",
            module="supervisor",
            details={"candidate_id": candidate_id},
        )

        return self.evaluator.evaluate(candidate_id)

    def begin_probation(self, candidate_id: str) -> SupervisorStateSnapshot:
        self._guard_emergency_stop()

        self.state.begin_probation(candidate_id)

        self.audit.record(
            action="begin_probation",
            status="running",
            module="supervisor",
            details={"candidate_id": candidate_id},
        )

        return self.state.transition(SupervisorStatus.PROBATION)

    def promote_candidate(self, candidate_id: str) -> Any:
        self._guard_emergency_stop()

        if self.promotion_manager is None:
            raise RuntimeError(
                "No promotion manager has been configured for this supervisor."
            )

        result = self.promotion_manager.promote(candidate_id)

        self.state.set_active_production_version(candidate_id)
        self.state.record_promotion()
        self.state.end_probation()
        self.state.transition(SupervisorStatus.HEALTHY)

        self.audit.record(
            action="promote_candidate",
            status="completed",
            module="supervisor",
            details={"candidate_id": candidate_id},
        )

        return result

    def reject_candidate(self, candidate_id: str, reason: str) -> Any:
        self._guard_emergency_stop()

        result = None

        if self.promotion_manager is not None:
            result = self.promotion_manager.reject(candidate_id, reason)

        self.state.increment_candidate_failures()

        self.audit.record(
            action="reject_candidate",
            status="completed",
            module="supervisor",
            details={"candidate_id": candidate_id, "reason": reason},
        )

        return result

    def rollback(
        self,
        reason: str,
        failed_candidate_id: str | None = None,
        production_health_checks: list[HealthCheck] | None = None,
    ) -> RecoveryResult:
        self._guard_emergency_stop()

        if self.recovery_manager is None:
            raise RuntimeError(
                "No recovery manager has been configured for this supervisor."
            )

        self.state.transition(SupervisorStatus.RECOVERING)

        result = self.recovery_manager.recover(
            reason=reason,
            failed_candidate_id=failed_candidate_id,
            production_health_checks=production_health_checks,
        )

        return result

    def enter_maintenance(self, reason: str) -> SupervisorStateSnapshot:
        self.state.set_maintenance_mode(True)
        self.state.set_last_rollback_reason(reason)

        self.audit.record(
            action="enter_maintenance",
            status="completed",
            module="supervisor",
            risk="high",
            details={"reason": reason},
        )

        current = self.state.snapshot().status

        if current == SupervisorStatus.MAINTENANCE:
            return self.state.snapshot()

        return self.state.transition(SupervisorStatus.MAINTENANCE)

    def clear_emergency_stop(self) -> SupervisorStateSnapshot:
        self.state.set_emergency_stop(False)

        self.audit.record(
            action="clear_emergency_stop",
            status="completed",
            module="supervisor",
        )

        return self.state.snapshot()

    def set_emergency_stop(self) -> SupervisorStateSnapshot:
        """Immediately halt autonomous action. Requires an explicit clear to resume."""

        self.state.set_emergency_stop(True)

        self.audit.record(
            action="emergency_stop",
            status="completed",
            module="supervisor",
            risk="high",
        )

        return self.state.snapshot()
