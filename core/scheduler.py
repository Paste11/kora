"""Time-based and recurring mission scheduling for Project Kora.

Purpose
-------
Kora's other systems (mission control, approval queue) act on demand.
The scheduler is what lets her act on a timer: run a health check every
morning, remind Ella about a deadline, or retry a failed mission later.

Responsibilities
-----------------
- Track one-off jobs that should run at (or after) a specific time.
- Track recurring jobs that should run every fixed interval.
- On each ``tick``, submit due jobs to ``MissionControl`` as missions
  (so they still go through the normal approval/risk pipeline) and
  reschedule recurring jobs for their next run.

Inputs
------
Job definitions (name, target module, payload, risk, approval
requirement) plus either a specific run time or a recurrence interval.

Outputs
-------
``ScheduledJob`` records, and the ``Mission`` objects created when a job
becomes due.

Dependencies
------------
``core.mission_control.MissionControl`` to actually create missions, and
``core.audit_log.AuditLog`` for a full audit trail of every scheduling
decision.

Failure Modes
--------------
- Unknown schedule id passed to ``cancel`` -> ``KeyError``.
- Non-positive recurrence interval -> ``ValueError`` at schedule time.

Future Expansion
-----------------
- Cron-style expressions instead of simple intervals.
- Persistence to disk so schedules survive a restart.
- Missed-run policies (skip vs. catch-up) for recurring jobs.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from datetime import datetime, timedelta
from typing import Any
from uuid import uuid4

from core.audit_log import AuditLog
from core.mission_control import Mission, MissionControl


@dataclass
class ScheduledJob:
    schedule_id: str
    name: str
    module: str
    payload: dict[str, Any]
    risk: str
    requires_approval: bool
    next_run: str
    interval_seconds: float | None
    active: bool


class Scheduler:
    """Owns time-based mission creation for Kora.

    The scheduler never executes anything directly. It only creates
    missions in ``MissionControl`` when they become due, so every
    scheduled action still passes through the same approval and audit
    pipeline as an on-demand request.
    """

    def __init__(
        self,
        missions: MissionControl,
        audit_log: AuditLog | None = None,
    ) -> None:
        self.missions = missions
        self.audit = audit_log or AuditLog()
        self.jobs: dict[str, ScheduledJob] = {}

    def schedule_once(
        self,
        name: str,
        module: str,
        run_at: datetime,
        payload: dict[str, Any] | None = None,
        risk: str = "low",
        requires_approval: bool = False,
    ) -> ScheduledJob:
        """Schedule a single mission to be created at (or after) ``run_at``."""

        job = ScheduledJob(
            schedule_id=str(uuid4()),
            name=name,
            module=module,
            payload=payload or {},
            risk=risk,
            requires_approval=requires_approval,
            next_run=run_at.isoformat(timespec="microseconds"),
            interval_seconds=None,
            active=True,
        )

        self.jobs[job.schedule_id] = job

        self.audit.record(
            action="schedule_once",
            status="scheduled",
            module="scheduler",
            details=asdict(job),
        )

        return job

    def schedule_recurring(
        self,
        name: str,
        module: str,
        interval_seconds: float,
        payload: dict[str, Any] | None = None,
        risk: str = "low",
        requires_approval: bool = False,
        first_run: datetime | None = None,
    ) -> ScheduledJob:
        """Schedule a mission to be created every ``interval_seconds``."""

        if interval_seconds <= 0:
            raise ValueError("interval_seconds must be greater than zero.")

        start_time = first_run or datetime.now()

        job = ScheduledJob(
            schedule_id=str(uuid4()),
            name=name,
            module=module,
            payload=payload or {},
            risk=risk,
            requires_approval=requires_approval,
            next_run=start_time.isoformat(timespec="microseconds"),
            interval_seconds=interval_seconds,
            active=True,
        )

        self.jobs[job.schedule_id] = job

        self.audit.record(
            action="schedule_recurring",
            status="scheduled",
            module="scheduler",
            details=asdict(job),
        )

        return job

    def cancel(self, schedule_id: str) -> ScheduledJob:
        job = self._get_job(schedule_id)
        job.active = False

        self.audit.record(
            action="cancel_schedule",
            status="completed",
            module="scheduler",
            details={"schedule_id": schedule_id},
        )

        return job

    def list_jobs(self) -> list[ScheduledJob]:
        return list(self.jobs.values())

    def tick(self, now: datetime | None = None) -> list[Mission]:
        """Create missions for every job that is due as of ``now``.

        Recurring jobs are automatically rescheduled for their next
        interval. This method is safe to call as often as needed (for
        example, from an idle-loop worker); jobs that are not yet due
        are left untouched.
        """

        current_time = now or datetime.now()
        created_missions: list[Mission] = []

        for job in self.jobs.values():
            if not job.active:
                continue

            if datetime.fromisoformat(job.next_run) > current_time:
                continue

            mission = self.missions.create_mission(
                name=job.name,
                module=job.module,
                payload=job.payload,
                risk=job.risk,
                requires_approval=job.requires_approval,
            )

            created_missions.append(mission)

            self.audit.record(
                action="run_scheduled_job",
                status="mission_created",
                module="scheduler",
                details={
                    "schedule_id": job.schedule_id,
                    "mission_id": mission.mission_id,
                },
            )

            if job.interval_seconds is None:
                job.active = False
            else:
                job.next_run = (
                    current_time
                    + timedelta(seconds=job.interval_seconds)
                ).isoformat(timespec="microseconds")

        return created_missions

    def _get_job(self, schedule_id: str) -> ScheduledJob:
        try:
            return self.jobs[schedule_id]
        except KeyError as error:
            raise KeyError(f"Unknown schedule: {schedule_id}") from error
