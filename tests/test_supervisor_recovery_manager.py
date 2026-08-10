"""Unit tests for supervisor.recovery_manager.RecoveryManager."""

from __future__ import annotations

from pathlib import Path

import pytest

from core.audit_log import AuditLog
from rollback.manager import RollbackManager
from self_development.candidate_manager import CandidateManager
from self_development.workspace_manager import WorkspaceManager
from supervisor.health_check import CheckOutcome, CheckSeverity, HealthCheck
from supervisor.recovery_manager import RecoveryManager
from supervisor.supervisor_state import SupervisorState, SupervisorStatus


@pytest.fixture
def audit(tmp_path: Path) -> AuditLog:
    return AuditLog(log_directory=tmp_path / "logs")


@pytest.fixture
def rollback_manager(tmp_path: Path, audit: AuditLog) -> RollbackManager:
    return RollbackManager(backup_root=tmp_path / "backups", audit_log=audit)


@pytest.fixture
def state(tmp_path: Path) -> SupervisorState:
    instance = SupervisorState(database_path=tmp_path / "supervisor_state.db")
    yield instance
    instance.close()


@pytest.fixture
def protected_file(tmp_path: Path) -> Path:
    target = tmp_path / "production" / "config.txt"
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text("good-version\n", encoding="utf-8")
    return target


@pytest.fixture
def recovery_manager(
    rollback_manager: RollbackManager, state: SupervisorState, audit: AuditLog
) -> RecoveryManager:
    return RecoveryManager(
        rollback_manager=rollback_manager,
        supervisor_state=state,
        candidate_manager=None,
        audit_log=audit,
    )


def test_recover_with_no_known_good_backup_enters_maintenance(
    recovery_manager: RecoveryManager, state: SupervisorState
) -> None:
    state.transition(SupervisorStatus.STARTING)
    state.transition(SupervisorStatus.HEALTHY)

    result = recovery_manager.recover(reason="production crashed")

    assert result.recovered is False
    assert result.entered_maintenance is True
    assert state.snapshot().maintenance_mode is True
    assert state.snapshot().status == SupervisorStatus.MAINTENANCE


def test_recover_restores_known_good_backup(
    recovery_manager: RecoveryManager,
    rollback_manager: RollbackManager,
    state: SupervisorState,
    protected_file: Path,
) -> None:
    backup = rollback_manager.create_backup(label="known-good", paths=[protected_file])
    rollback_manager.verify_backup(backup.backup_id)
    state.set_last_known_good_version(backup.backup_id)

    state.transition(SupervisorStatus.STARTING)
    state.transition(SupervisorStatus.HEALTHY)
    state.transition(SupervisorStatus.DEGRADED)

    protected_file.write_text("corrupted\n", encoding="utf-8")

    result = recovery_manager.recover(reason="production corrupted")

    assert result.recovered is True
    assert result.entered_maintenance is False
    assert protected_file.read_text(encoding="utf-8") == "good-version\n"
    assert state.snapshot().status == SupervisorStatus.HEALTHY


def test_recover_runs_post_restore_health_checks(
    recovery_manager: RecoveryManager,
    rollback_manager: RollbackManager,
    state: SupervisorState,
    protected_file: Path,
) -> None:
    backup = rollback_manager.create_backup(label="known-good", paths=[protected_file])
    rollback_manager.verify_backup(backup.backup_id)
    state.set_last_known_good_version(backup.backup_id)
    state.transition(SupervisorStatus.STARTING)
    state.transition(SupervisorStatus.HEALTHY)
    state.transition(SupervisorStatus.DEGRADED)

    passing_check = HealthCheck(
        name="always_passes",
        severity=CheckSeverity.REQUIRED,
        run=lambda: CheckOutcome(passed=True, message="ok"),
    )

    result = recovery_manager.recover(
        reason="production corrupted",
        production_health_checks=[passing_check],
    )

    assert result.recovered is True
    assert result.health_report is not None
    assert result.health_report.overall_passed is True


def test_recover_enters_maintenance_when_post_restore_health_checks_fail(
    recovery_manager: RecoveryManager,
    rollback_manager: RollbackManager,
    state: SupervisorState,
    protected_file: Path,
) -> None:
    backup = rollback_manager.create_backup(label="known-good", paths=[protected_file])
    rollback_manager.verify_backup(backup.backup_id)
    state.set_last_known_good_version(backup.backup_id)
    state.transition(SupervisorStatus.STARTING)
    state.transition(SupervisorStatus.HEALTHY)
    state.transition(SupervisorStatus.DEGRADED)

    failing_check = HealthCheck(
        name="always_fails",
        severity=CheckSeverity.REQUIRED,
        run=lambda: CheckOutcome(passed=False, message="still broken"),
    )

    result = recovery_manager.recover(
        reason="production corrupted",
        production_health_checks=[failing_check],
    )

    assert result.recovered is False
    assert result.entered_maintenance is True
    assert state.snapshot().status == SupervisorStatus.MAINTENANCE


def test_recover_increments_candidate_failure_counter(
    recovery_manager: RecoveryManager,
    rollback_manager: RollbackManager,
    state: SupervisorState,
    protected_file: Path,
) -> None:
    backup = rollback_manager.create_backup(label="known-good", paths=[protected_file])
    rollback_manager.verify_backup(backup.backup_id)
    state.set_last_known_good_version(backup.backup_id)
    state.transition(SupervisorStatus.STARTING)
    state.transition(SupervisorStatus.HEALTHY)
    state.transition(SupervisorStatus.DEGRADED)

    recovery_manager.recover(reason="crash")

    assert state.snapshot().consecutive_candidate_failures == 1


def test_recover_is_idempotent_when_called_twice(
    recovery_manager: RecoveryManager,
    rollback_manager: RollbackManager,
    state: SupervisorState,
    protected_file: Path,
) -> None:
    backup = rollback_manager.create_backup(label="known-good", paths=[protected_file])
    rollback_manager.verify_backup(backup.backup_id)
    state.set_last_known_good_version(backup.backup_id)
    state.transition(SupervisorStatus.STARTING)
    state.transition(SupervisorStatus.HEALTHY)
    state.transition(SupervisorStatus.DEGRADED)

    first_result = recovery_manager.recover(reason="crash")
    state.transition(SupervisorStatus.DEGRADED)
    second_result = recovery_manager.recover(reason="crash again")

    assert first_result.recovered is True
    assert second_result.recovered is True
    assert protected_file.read_text(encoding="utf-8") == "good-version\n"


def test_recover_quarantines_a_failed_candidate(
    tmp_path: Path,
    rollback_manager: RollbackManager,
    state: SupervisorState,
    audit: AuditLog,
    protected_file: Path,
) -> None:
    workspace_manager = WorkspaceManager(
        project_root=tmp_path,
        workspace_root=tmp_path / "workspaces",
        database_path=tmp_path / "workspaces.db",
        audit_log=audit,
    )
    candidate_manager = CandidateManager(
        candidate_root=tmp_path / "candidates",
        quarantine_root=tmp_path / "quarantine",
        database_path=tmp_path / "candidates.db",
        audit_log=audit,
    )

    source_dir = tmp_path / "source_project"
    source_dir.mkdir()
    (source_dir / "file.py").write_text("x = 1\n", encoding="utf-8")

    workspace = workspace_manager.create_workspace(
        name="candidate-workspace",
        include_paths=[source_dir / "file.py"],
        reason="test candidate",
    )
    candidate = candidate_manager.create_candidate(
        name="candidate-under-test",
        source_directory=Path(workspace.workspace_directory),
        reason="test",
        parent_version="v1",
    )

    recovery_manager = RecoveryManager(
        rollback_manager=rollback_manager,
        supervisor_state=state,
        candidate_manager=candidate_manager,
        audit_log=audit,
    )

    backup = rollback_manager.create_backup(label="known-good", paths=[protected_file])
    rollback_manager.verify_backup(backup.backup_id)
    state.set_last_known_good_version(backup.backup_id)
    state.transition(SupervisorStatus.STARTING)
    state.transition(SupervisorStatus.HEALTHY)
    state.transition(SupervisorStatus.DEGRADED)

    result = recovery_manager.recover(
        reason="candidate failed",
        failed_candidate_id=candidate.candidate_id,
    )

    assert result.quarantined_candidate_id == candidate.candidate_id
    reloaded = candidate_manager.load_candidate(candidate.candidate_id)
    assert reloaded.status == "deleted"

    # Calling recover again with the same candidate must not raise.
    state.transition(SupervisorStatus.DEGRADED)
    second_result = recovery_manager.recover(
        reason="candidate failed again",
        failed_candidate_id=candidate.candidate_id,
    )
    assert second_result.quarantined_candidate_id == candidate.candidate_id
