"""Unit tests for supervisor.crash_detector.CrashDetector."""

from __future__ import annotations

import pytest

from config.supervisor_config import CrashDetectorConfig
from supervisor.crash_detector import CrashAction, CrashDetector


class _FakeClock:
    """A controllable clock so tests never sleep in real time."""

    def __init__(self, start: float = 0.0) -> None:
        self.current = start

    def __call__(self) -> float:
        return self.current

    def advance(self, seconds: float) -> None:
        self.current += seconds


@pytest.fixture
def clock() -> _FakeClock:
    return _FakeClock()


@pytest.fixture
def config() -> CrashDetectorConfig:
    return CrashDetectorConfig(
        maximum_startup_retries=2,
        maximum_failures_in_window=3,
        failure_window_seconds=600.0,
        heartbeat_timeout_seconds=30.0,
        maximum_automatic_restarts_per_day=2,
    )


def test_no_events_yields_continue(clock: _FakeClock, config: CrashDetectorConfig) -> None:
    detector = CrashDetector(config=config, clock=clock)
    verdict = detector.evaluate()

    assert verdict.action == CrashAction.CONTINUE


def test_single_failure_with_retries_left_recommends_retry(
    clock: _FakeClock, config: CrashDetectorConfig
) -> None:
    detector = CrashDetector(config=config, clock=clock)
    detector.record_startup_attempt()
    detector.record_exit(exit_code=1)

    verdict = detector.evaluate()

    assert verdict.action == CrashAction.RETRY


def test_exceeding_startup_retries_rejects_candidate(
    clock: _FakeClock, config: CrashDetectorConfig
) -> None:
    detector = CrashDetector(config=config, clock=clock, is_production=False)

    for _ in range(4):
        detector.record_startup_attempt()

    verdict = detector.evaluate()

    assert verdict.action == CrashAction.REJECT_CANDIDATE


def test_exceeding_startup_retries_on_production_rolls_back(
    clock: _FakeClock, config: CrashDetectorConfig
) -> None:
    detector = CrashDetector(config=config, clock=clock, is_production=True)

    for _ in range(4):
        detector.record_startup_attempt()

    verdict = detector.evaluate()

    assert verdict.action == CrashAction.ROLLBACK_PRODUCTION


def test_too_many_failures_in_window_rejects_candidate(
    clock: _FakeClock, config: CrashDetectorConfig
) -> None:
    detector = CrashDetector(config=config, clock=clock, is_production=False)

    for _ in range(4):
        detector.record_exception()

    verdict = detector.evaluate()

    assert verdict.action == CrashAction.REJECT_CANDIDATE


def test_failures_outside_window_are_ignored(
    clock: _FakeClock, config: CrashDetectorConfig
) -> None:
    detector = CrashDetector(config=config, clock=clock, is_production=False)

    for _ in range(4):
        detector.record_exception()

    clock.advance(config.failure_window_seconds + 1)

    verdict = detector.evaluate()

    assert verdict.action == CrashAction.CONTINUE


def test_missing_heartbeat_rejects_candidate(
    clock: _FakeClock, config: CrashDetectorConfig
) -> None:
    detector = CrashDetector(config=config, clock=clock, is_production=False)
    detector.record_heartbeat()

    clock.advance(config.heartbeat_timeout_seconds + 1)

    verdict = detector.evaluate()

    assert verdict.action == CrashAction.REJECT_CANDIDATE


def test_heartbeat_within_timeout_is_healthy(
    clock: _FakeClock, config: CrashDetectorConfig
) -> None:
    detector = CrashDetector(config=config, clock=clock, is_production=False)
    detector.record_heartbeat()

    clock.advance(1.0)

    verdict = detector.evaluate()

    assert verdict.action == CrashAction.CONTINUE


def test_excessive_restarts_enters_maintenance(
    clock: _FakeClock, config: CrashDetectorConfig
) -> None:
    detector = CrashDetector(config=config, clock=clock, is_production=True)

    for _ in range(4):
        detector.record_restart()

    verdict = detector.evaluate()

    assert verdict.action == CrashAction.ENTER_MAINTENANCE


def test_restarts_outside_a_day_are_ignored(
    clock: _FakeClock, config: CrashDetectorConfig
) -> None:
    detector = CrashDetector(config=config, clock=clock, is_production=True)

    for _ in range(4):
        detector.record_restart()

    clock.advance(86400.0 + 1.0)

    verdict = detector.evaluate()

    assert verdict.action != CrashAction.ENTER_MAINTENANCE
