from __future__ import annotations

from dataclasses import asdict
from typing import Any

from core.audit_log import AuditLog
from core.mission_control import Mission


class ApprovalQueue:
    def __init__(
        self,
        audit_log: AuditLog | None = None,
    ) -> None:
        self.audit = audit_log or AuditLog()
        self.items: dict[str, Mission] = {}

    def add(self, mission: Mission) -> None:
        if not mission.requires_approval:
            raise ValueError(
                "Mission does not require approval."
            )

        self.items[mission.mission_id] = mission

        self.audit.record(
            action="queue_approval",
            status="pending",
            module="approval_queue",
            risk=mission.risk,
            requires_approval=True,
            details=asdict(mission),
        )

    def pending(self) -> list[Mission]:
        return [
            mission
            for mission in self.items.values()
            if mission.status == "pending_approval"
        ]

    def approve(
        self,
        mission_id: str,
        mission_control: Any,
    ) -> Mission:
        mission = self._get(mission_id)
        mission_control.approve(mission_id)

        self.audit.record(
            action="approve_request",
            status="completed",
            module="approval_queue",
            details={"mission_id": mission_id},
        )

        return mission

    def deny(
        self,
        mission_id: str,
        mission_control: Any,
    ) -> Mission:
        mission = self._get(mission_id)
        mission_control.deny(mission_id)

        self.audit.record(
            action="deny_request",
            status="completed",
            module="approval_queue",
            details={"mission_id": mission_id},
        )

        return mission

    def _get(self, mission_id: str) -> Mission:
        try:
            return self.items[mission_id]
        except KeyError as error:
            raise KeyError(
                f"Unknown approval request: {mission_id}"
            ) from error