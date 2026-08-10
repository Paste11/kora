"""Unit tests for core.approval_queue.ApprovalQueue."""

from __future__ import annotations

import pytest

from core.approval_queue import ApprovalQueue
from core.mission_control import MissionControl


def storage_handler(payload: dict) -> dict:
    return {"success": True, "payload": payload}


def test_add_requires_approval_flag() -> None:
    queue = ApprovalQueue()
    control = MissionControl()

    mission = control.create_mission(
        name="Low risk",
        module="computer",
        requires_approval=False,
    )

    with pytest.raises(ValueError):
        queue.add(mission)


def test_add_and_pending_returns_mission() -> None:
    queue = ApprovalQueue()
    control = MissionControl()

    mission = control.create_mission(
        name="Restart computer",
        module="devices",
        risk="high",
        requires_approval=True,
    )

    queue.add(mission)

    pending = queue.pending()

    assert len(pending) == 1
    assert pending[0].mission_id == mission.mission_id


def test_approve_updates_mission_control_status() -> None:
    queue = ApprovalQueue()
    control = MissionControl()
    control.register_handler(module="computer", handler=storage_handler)

    mission = control.create_mission(
        name="High risk task",
        module="computer",
        risk="high",
        requires_approval=True,
    )

    queue.add(mission)
    queue.approve(mission.mission_id, control)

    assert mission.status == "queued"

    result = control.execute(mission.mission_id)
    assert result == {"success": True, "payload": {}}


def test_deny_updates_mission_control_status() -> None:
    queue = ApprovalQueue()
    control = MissionControl()

    mission = control.create_mission(
        name="High risk task",
        module="computer",
        risk="high",
        requires_approval=True,
    )

    queue.add(mission)
    queue.deny(mission.mission_id, control)

    assert mission.status == "denied"


def test_operating_on_unknown_mission_raises_key_error() -> None:
    queue = ApprovalQueue()
    control = MissionControl()

    with pytest.raises(KeyError):
        queue.approve("does-not-exist", control)
