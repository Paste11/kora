"""Unit tests for core.mission_control.MissionControl."""

from __future__ import annotations

import pytest

from core.mission_control import MissionControl


def storage_handler(payload: dict) -> dict:
    return {
        "drive": payload.get("drive", "C:"),
        "message": "Storage checked successfully.",
    }


def failing_handler(payload: dict) -> dict:
    raise RuntimeError("simulated failure")


def test_create_mission_without_approval_is_queued() -> None:
    control = MissionControl()

    mission = control.create_mission(
        name="Check laptop storage",
        module="computer",
        payload={"drive": "C:"},
        risk="low",
        requires_approval=False,
    )

    assert mission.status == "queued"
    assert mission.requires_approval is False


def test_create_mission_requiring_approval_is_pending() -> None:
    control = MissionControl()

    mission = control.create_mission(
        name="Restart computer",
        module="devices",
        risk="high",
        requires_approval=True,
    )

    assert mission.status == "pending_approval"


def test_execute_runs_registered_handler_and_marks_completed() -> None:
    control = MissionControl()
    control.register_handler(module="computer", handler=storage_handler)

    mission = control.create_mission(
        name="Check laptop storage",
        module="computer",
        payload={"drive": "C:"},
    )

    result = control.execute(mission.mission_id)

    assert result == {
        "drive": "C:",
        "message": "Storage checked successfully.",
    }
    assert mission.status == "completed"


def test_execute_without_approval_raises_permission_error() -> None:
    control = MissionControl()
    control.register_handler(module="devices", handler=storage_handler)

    mission = control.create_mission(
        name="Restart computer",
        module="devices",
        requires_approval=True,
    )

    with pytest.raises(PermissionError):
        control.execute(mission.mission_id)


def test_execute_without_registered_handler_raises_key_error() -> None:
    control = MissionControl()

    mission = control.create_mission(name="Orphan mission", module="unregistered")

    with pytest.raises(KeyError):
        control.execute(mission.mission_id)


def test_execute_marks_mission_failed_and_reraises_on_handler_error() -> None:
    control = MissionControl()
    control.register_handler(module="computer", handler=failing_handler)

    mission = control.create_mission(name="Broken mission", module="computer")

    with pytest.raises(RuntimeError, match="simulated failure"):
        control.execute(mission.mission_id)

    assert mission.status == "failed"


def test_approve_transitions_mission_to_queued() -> None:
    control = MissionControl()

    mission = control.create_mission(
        name="Restart computer",
        module="devices",
        requires_approval=True,
    )

    approved = control.approve(mission.mission_id)

    assert approved.status == "queued"


def test_approve_mission_without_approval_requirement_raises() -> None:
    control = MissionControl()

    mission = control.create_mission(name="Low risk", module="computer")

    with pytest.raises(ValueError):
        control.approve(mission.mission_id)


def test_deny_transitions_mission_to_denied() -> None:
    control = MissionControl()

    mission = control.create_mission(
        name="Restart computer",
        module="devices",
        requires_approval=True,
    )

    denied = control.deny(mission.mission_id)

    assert denied.status == "denied"


def test_deny_completed_mission_raises_value_error() -> None:
    control = MissionControl()
    control.register_handler(module="computer", handler=storage_handler)

    mission = control.create_mission(name="Check storage", module="computer")
    control.execute(mission.mission_id)

    with pytest.raises(ValueError):
        control.deny(mission.mission_id)


def test_execute_unknown_mission_raises_key_error() -> None:
    control = MissionControl()

    with pytest.raises(KeyError):
        control.execute("does-not-exist")


def test_list_missions_returns_all_created_missions() -> None:
    control = MissionControl()

    control.create_mission(name="First", module="computer")
    control.create_mission(name="Second", module="computer")

    missions = control.list_missions()

    assert len(missions) == 2
    assert {mission.name for mission in missions} == {"First", "Second"}
