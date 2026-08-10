"""Unit tests for promotion.probation_monitor."""

from __future__ import annotations

from pathlib import Path

import pytest

from config.supervisor_config import ProbationConfig
from core.audit_log import AuditLog
from promotion.probation_monitor import ProbationMonitor, ProbationStatus


class FakeClock:
    """A controllable clock for deterministic probation-window tests."""

    def __init__(self, start: float = 0.0) -> None:
        self.current = start

    def __call__(self) -> float:
        return self.current

    def advance(self, seconds: float) -> None:
        self.current += seconds


@pytest.fixture
def clock() -> FakeClock:
    return FakeClock()


@pytest.fixture
def monitor(tmp_path: Path, clock: FakeClock) -> ProbationMonitor:
    return ProbationMonitor(
        config=ProbationConfig(
            probation_duration_seconds=3600.0,
            maximum_crash_count=0,
            maximum_restart_count=1,
        ),
        audit_log=AuditLog(log_directory=tmp_path / "logs"),
        clock=clock,
    )


def test_probation_running_before_duration_elapses(
    monitor: ProbationMonitor, clock: FakeClock
) -> None:
    monitor.begin("candidate_1")
    clock.advance(1800.0)

    result = monitor.check("candidate_1")

    assert result.status == ProbationStatus.RUNNING


def test_probation_satisfied_after_duration_elapses_with_no_issues(
    monitor: ProbationMonitor, clock: FakeClock
) -> None:
    monitor.begin("candidate_1")
    clock.advance(3600.0)

    result = monitor.check("candidate_1")

    assert result.status == ProbationStatus.SATISFIED


def test_probation_fails_immediately_on_crash_beyond_maximum(
    monitor: ProbationMonitor, clock: FakeClock
) -> None:
    monitor.begin("candidate_1")
    monitor.record_crash("candidate_1")
    clock.advance(10.0)

    result = monitor.check("candidate_1")

    assert result.status == ProbationStatus.FAILED
    assert "crash" in result.reason.lower()


def test_probation_fails_when_restart_count_exceeds_maximum(
    monitor: ProbationMonitor, clock: FakeClock
) -> None:
    monitor.begin("candidate_1")
    monitor.record_restart("candidate_1")
    monitor.record_restart("candidate_1")
    clock.advance(10.0)

    result = monitor.check("candidate_1")

    assert result.status == ProbationStatus.FAILED
    assert "restart" in result.reason.lower()


def test_single_restart_within_maximum_does_not_fail(
    monitor: ProbationMonitor, clock: FakeClock
) -> None:
    monitor.begin("candidate_1")
    monitor.record_restart("candidate_1")
    clock.advance(3600.0)

    result = monitor.check("candidate_1")

    assert result.status == ProbationStatus.SATISFIED


def test_check_unknown_candidate_raises_key_error(monitor: ProbationMonitor) -> None:
    with pytest.raises(KeyError):
        monitor.check("unknown_candidate")


def test_end_removes_tracking(monitor: ProbationMonitor) -> None:
    monitor.begin("candidate_1")
    monitor.end("candidate_1")

    with pytest.raises(KeyError):
        monitor.check("candidate_1")


def test_elapsed_seconds_reported_accurately(
    monitor: ProbationMonitor, clock: FakeClock
) -> None:
    monitor.begin("candidate_1")
    clock.advance(120.0)

    result = monitor.check("candidate_1")

    assert result.elapsed_seconds == pytest.approx(120.0)
