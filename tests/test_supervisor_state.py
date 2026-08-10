"""Unit tests for supervisor.supervisor_state.SupervisorState."""

from __future__ import annotations

from pathlib import Path

import pytest

from supervisor.supervisor_state import (
    InvalidTransitionError,
    SupervisorState,
    SupervisorStatus,
)


@pytest.fixture
def state(tmp_path: Path) -> SupervisorState:
    instance = SupervisorState(database_path=tmp_path / "supervisor_state.db")
    yield instance
    instance.close()


def test_initial_status_is_stopped(state: SupervisorState) -> None:
    assert state.snapshot().status == SupervisorStatus.STOPPED


def test_valid_transition_succeeds(state: SupervisorState) -> None:
    snapshot = state.transition(SupervisorStatus.STARTING)
    assert snapshot.status == SupervisorStatus.STARTING

    snapshot = state.transition(SupervisorStatus.HEALTHY)
    assert snapshot.status == SupervisorStatus.HEALTHY


def test_invalid_transition_raises(state: SupervisorState) -> None:
    with pytest.raises(InvalidTransitionError):
        state.transition(SupervisorStatus.PROBATION)


def test_self_transition_is_always_allowed(state: SupervisorState) -> None:
    state.transition(SupervisorStatus.STARTING)
    snapshot = state.transition(SupervisorStatus.STARTING)
    assert snapshot.status == SupervisorStatus.STARTING


def test_startup_failure_counter_increments_and_resets(state: SupervisorState) -> None:
    assert state.increment_startup_failures() == 1
    assert state.increment_startup_failures() == 2

    state.reset_startup_failures()
    assert state.snapshot().consecutive_startup_failures == 0


def test_candidate_failure_counter_increments_and_resets(state: SupervisorState) -> None:
    assert state.increment_candidate_failures() == 1

    state.reset_candidate_failures()
    assert state.snapshot().consecutive_candidate_failures == 0


def test_probation_lifecycle(state: SupervisorState) -> None:
    state.begin_probation("candidate-42")
    snapshot = state.snapshot()

    assert snapshot.current_probation_candidate == "candidate-42"
    assert snapshot.probation_start_time is not None

    state.end_probation()
    snapshot = state.snapshot()

    assert snapshot.current_probation_candidate is None
    assert snapshot.probation_start_time is None


def test_maintenance_and_emergency_stop_toggles(state: SupervisorState) -> None:
    state.set_maintenance_mode(True)
    state.set_emergency_stop(True)

    snapshot = state.snapshot()
    assert snapshot.maintenance_mode is True
    assert snapshot.emergency_stop is True

    state.set_maintenance_mode(False)
    state.set_emergency_stop(False)

    snapshot = state.snapshot()
    assert snapshot.maintenance_mode is False
    assert snapshot.emergency_stop is False


def test_state_survives_reopening_the_same_database(tmp_path: Path) -> None:
    database_path = tmp_path / "supervisor_state.db"

    first = SupervisorState(database_path=database_path)
    first.transition(SupervisorStatus.STARTING)
    first.transition(SupervisorStatus.HEALTHY)
    first.set_active_production_version("v1")
    first.close()

    second = SupervisorState(database_path=database_path)
    snapshot = second.snapshot()

    assert snapshot.status == SupervisorStatus.HEALTHY
    assert snapshot.active_production_version == "v1"
    second.close()


def test_record_promotion_sets_timestamp(state: SupervisorState) -> None:
    state.record_promotion()
    assert state.snapshot().last_promotion_time is not None


def test_set_last_rollback_reason(state: SupervisorState) -> None:
    state.set_last_rollback_reason("candidate crashed")
    assert state.snapshot().last_rollback_reason == "candidate crashed"
