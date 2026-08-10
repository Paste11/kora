"""Unit tests for core.scheduler.Scheduler."""

from __future__ import annotations

from datetime import datetime, timedelta
from pathlib import Path

import pytest

from core.audit_log import AuditLog
from core.mission_control import MissionControl
from core.scheduler import Scheduler


@pytest.fixture
def mission_control(tmp_path: Path) -> MissionControl:
    audit = AuditLog(log_directory=tmp_path / "logs")
    return MissionControl(audit_log=audit)


@pytest.fixture
def scheduler(mission_control: MissionControl) -> Scheduler:
    return Scheduler(missions=mission_control, audit_log=mission_control.audit)


def test_schedule_once_creates_a_pending_job(scheduler: Scheduler) -> None:
    job = scheduler.schedule_once(
        name="morning-check",
        module="security",
        run_at=datetime.now() + timedelta(hours=1),
    )

    assert job.active is True
    assert job.interval_seconds is None


def test_tick_ignores_jobs_not_yet_due(scheduler: Scheduler) -> None:
    scheduler.schedule_once(
        name="future-job",
        module="security",
        run_at=datetime.now() + timedelta(hours=1),
    )

    created = scheduler.tick(now=datetime.now())

    assert created == []


def test_tick_creates_mission_for_due_one_off_job(scheduler: Scheduler) -> None:
    run_at = datetime.now() - timedelta(seconds=1)
    job = scheduler.schedule_once(
        name="overdue-job",
        module="security",
        run_at=run_at,
        payload={"target": "laptop"},
    )

    created = scheduler.tick()

    assert len(created) == 1
    assert created[0].name == "overdue-job"
    assert created[0].payload == {"target": "laptop"}
    assert scheduler.jobs[job.schedule_id].active is False


def test_tick_reschedules_recurring_jobs(scheduler: Scheduler) -> None:
    now = datetime.now()
    job = scheduler.schedule_recurring(
        name="heartbeat",
        module="security",
        interval_seconds=60,
        first_run=now - timedelta(seconds=1),
    )

    first_tick = scheduler.tick(now=now)
    assert len(first_tick) == 1

    stored_job = scheduler.jobs[job.schedule_id]
    assert stored_job.active is True
    assert datetime.fromisoformat(stored_job.next_run) > now

    # Not due yet immediately after rescheduling.
    second_tick = scheduler.tick(now=now)
    assert second_tick == []


def test_schedule_recurring_rejects_non_positive_interval(scheduler: Scheduler) -> None:
    with pytest.raises(ValueError):
        scheduler.schedule_recurring(
            name="broken",
            module="security",
            interval_seconds=0,
        )


def test_cancel_deactivates_a_job(scheduler: Scheduler) -> None:
    job = scheduler.schedule_once(
        name="cancel-me",
        module="security",
        run_at=datetime.now() - timedelta(seconds=1),
    )

    scheduler.cancel(job.schedule_id)
    created = scheduler.tick()

    assert created == []
    assert scheduler.jobs[job.schedule_id].active is False


def test_cancel_unknown_schedule_raises_key_error(scheduler: Scheduler) -> None:
    with pytest.raises(KeyError):
        scheduler.cancel("does-not-exist")


def test_list_jobs_returns_every_scheduled_job(scheduler: Scheduler) -> None:
    scheduler.schedule_once(
        name="job-one",
        module="security",
        run_at=datetime.now() + timedelta(hours=1),
    )
    scheduler.schedule_recurring(
        name="job-two",
        module="security",
        interval_seconds=30,
    )

    assert len(scheduler.list_jobs()) == 2


def test_tick_respects_mission_approval_requirement(scheduler: Scheduler) -> None:
    scheduler.schedule_once(
        name="risky-job",
        module="security",
        run_at=datetime.now() - timedelta(seconds=1),
        risk="high",
        requires_approval=True,
    )

    created = scheduler.tick()

    assert len(created) == 1
    assert created[0].status == "pending_approval"
