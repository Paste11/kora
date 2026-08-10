"""Unit tests for supervisor.supervisor.Supervisor."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

from core.audit_log import AuditLog
from rollback.manager import RollbackManager
from supervisor.health_check import CheckOutcome, CheckSeverity, HealthCheck
from supervisor.recovery_manager import RecoveryManager
from supervisor.supervisor import EmergencyStopActiveError, Supervisor
from supervisor.supervisor_state import SupervisorState, SupervisorStatus


class _FakeEvaluator:
    def __init__(self, verdict: str = "PROMOTE") -> None:
        self.verdict = verdict
        self.evaluated: list[str] = []

    def evaluate(self, candidate_id: str) -> str:
        self.evaluated.append(candidate_id)
        return self.verdict


class _FakePromotionManager:
    def __init__(self) -> None:
        self.promoted: list[str] = []
        self.rejected: list[tuple[str, str]] = []

    def promote(self, candidate_id: str) -> str:
        self.promoted.append(candidate_id)
        return "promoted"

    def reject(self, candidate_id: str, reason: str) -> str:
        self.rejected.append((candidate_id, reason))
        return "rejected"


@pytest.fixture
def audit(tmp_path: Path) -> AuditLog:
    return AuditLog(log_directory=tmp_path / "logs")


@pytest.fixture
def state(tmp_path: Path) -> SupervisorState:
    instance = SupervisorState(database_path=tmp_path / "supervisor_state.db")
    yield instance
    instance.close()


def _passing_checks() -> list[HealthCheck]:
    return [
        HealthCheck(
            name="always_passes",
            severity=CheckSeverity.REQUIRED,
            run=lambda: CheckOutcome(passed=True, message="ok"),
        )
    ]


def _failing_checks() -> list[HealthCheck]:
    return [
        HealthCheck(
            name="always_fails",
            severity=CheckSeverity.REQUIRED,
            run=lambda: CheckOutcome(passed=False, message="broken"),
        )
    ]


def test_start_transitions_to_healthy_when_checks_pass(
    state: SupervisorState, audit: AuditLog
) -> None:
    supervisor = Supervisor(state=state, health_checks=_passing_checks, audit_log=audit)

    snapshot = supervisor.start()

    assert snapshot.status == SupervisorStatus.HEALTHY
    assert snapshot.consecutive_startup_failures == 0


def test_start_transitions_to_failed_when_checks_fail(
    state: SupervisorState, audit: AuditLog
) -> None:
    supervisor = Supervisor(state=state, health_checks=_failing_checks, audit_log=audit)

    snapshot = supervisor.start()

    assert snapshot.status == SupervisorStatus.FAILED
    assert snapshot.consecutive_startup_failures == 1


def test_stop_transitions_to_stopped(state: SupervisorState, audit: AuditLog) -> None:
    supervisor = Supervisor(state=state, health_checks=_passing_checks, audit_log=audit)
    supervisor.start()

    snapshot = supervisor.stop()

    assert snapshot.status == SupervisorStatus.STOPPED


def test_emergency_stop_blocks_all_actions(state: SupervisorState, audit: AuditLog) -> None:
    supervisor = Supervisor(state=state, health_checks=_passing_checks, audit_log=audit)
    supervisor.set_emergency_stop()

    with pytest.raises(EmergencyStopActiveError):
        supervisor.start()


def test_clear_emergency_stop_allows_actions_again(
    state: SupervisorState, audit: AuditLog
) -> None:
    supervisor = Supervisor(state=state, health_checks=_passing_checks, audit_log=audit)
    supervisor.set_emergency_stop()
    supervisor.clear_emergency_stop()

    snapshot = supervisor.start()
    assert snapshot.status == SupervisorStatus.HEALTHY


def test_evaluate_candidate_delegates_to_injected_evaluator(
    state: SupervisorState, audit: AuditLog
) -> None:
    evaluator = _FakeEvaluator(verdict="PROMOTE")
    supervisor = Supervisor(
        state=state, health_checks=_passing_checks, evaluator=evaluator, audit_log=audit
    )

    verdict = supervisor.evaluate_candidate("candidate-1")

    assert verdict == "PROMOTE"
    assert evaluator.evaluated == ["candidate-1"]
    assert state.snapshot().current_candidate_version == "candidate-1"


def test_evaluate_candidate_without_evaluator_raises(
    state: SupervisorState, audit: AuditLog
) -> None:
    supervisor = Supervisor(state=state, health_checks=_passing_checks, audit_log=audit)

    with pytest.raises(RuntimeError):
        supervisor.evaluate_candidate("candidate-1")


def test_begin_probation_transitions_state(state: SupervisorState, audit: AuditLog) -> None:
    supervisor = Supervisor(state=state, health_checks=_passing_checks, audit_log=audit)
    supervisor.start()

    snapshot = supervisor.begin_probation("candidate-1")

    assert snapshot.status == SupervisorStatus.PROBATION
    assert snapshot.current_probation_candidate == "candidate-1"


def test_promote_candidate_updates_state_and_delegates(
    state: SupervisorState, audit: AuditLog
) -> None:
    promotion_manager = _FakePromotionManager()
    supervisor = Supervisor(
        state=state,
        health_checks=_passing_checks,
        promotion_manager=promotion_manager,
        audit_log=audit,
    )
    supervisor.start()
    supervisor.begin_probation("candidate-1")

    result = supervisor.promote_candidate("candidate-1")

    assert result == "promoted"
    assert promotion_manager.promoted == ["candidate-1"]
    snapshot = state.snapshot()
    assert snapshot.status == SupervisorStatus.HEALTHY
    assert snapshot.active_production_version == "candidate-1"
    assert snapshot.current_probation_candidate is None


def test_reject_candidate_updates_failure_counter(
    state: SupervisorState, audit: AuditLog
) -> None:
    promotion_manager = _FakePromotionManager()
    supervisor = Supervisor(
        state=state,
        health_checks=_passing_checks,
        promotion_manager=promotion_manager,
        audit_log=audit,
    )

    supervisor.reject_candidate("candidate-1", reason="tests failed")

    assert promotion_manager.rejected == [("candidate-1", "tests failed")]
    assert state.snapshot().consecutive_candidate_failures == 1


def test_enter_maintenance_sets_flag_and_transitions(
    state: SupervisorState, audit: AuditLog
) -> None:
    supervisor = Supervisor(state=state, health_checks=_passing_checks, audit_log=audit)
    supervisor.start()

    snapshot = supervisor.enter_maintenance(reason="operator requested")

    assert snapshot.status == SupervisorStatus.MAINTENANCE
    assert snapshot.maintenance_mode is True
    assert snapshot.last_rollback_reason == "operator requested"


def test_enter_maintenance_is_idempotent(state: SupervisorState, audit: AuditLog) -> None:
    supervisor = Supervisor(state=state, health_checks=_passing_checks, audit_log=audit)
    supervisor.start()

    supervisor.enter_maintenance(reason="first")
    snapshot = supervisor.enter_maintenance(reason="second")

    assert snapshot.status == SupervisorStatus.MAINTENANCE


def test_rollback_delegates_to_recovery_manager(
    tmp_path: Path, state: SupervisorState, audit: AuditLog
) -> None:
    rollback_manager = RollbackManager(backup_root=tmp_path / "backups", audit_log=audit)
    protected_file = tmp_path / "config.txt"
    protected_file.write_text("good\n", encoding="utf-8")

    backup = rollback_manager.create_backup(label="known-good", paths=[protected_file])
    rollback_manager.verify_backup(backup.backup_id)
    state.set_last_known_good_version(backup.backup_id)

    recovery_manager = RecoveryManager(
        rollback_manager=rollback_manager, supervisor_state=state, audit_log=audit
    )
    supervisor = Supervisor(
        state=state,
        health_checks=_passing_checks,
        recovery_manager=recovery_manager,
        audit_log=audit,
    )
    supervisor.start()

    protected_file.write_text("corrupted\n", encoding="utf-8")

    result = supervisor.rollback(reason="production corrupted")

    assert result.recovered is True
    assert protected_file.read_text(encoding="utf-8") == "good\n"


def test_rollback_without_recovery_manager_raises(
    state: SupervisorState, audit: AuditLog
) -> None:
    supervisor = Supervisor(state=state, health_checks=_passing_checks, audit_log=audit)
    supervisor.start()

    with pytest.raises(RuntimeError):
        supervisor.rollback(reason="production corrupted")
