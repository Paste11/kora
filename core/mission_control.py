from __future__ import annotations

from dataclasses import asdict, dataclass
from datetime import datetime
from typing import Any
from uuid import uuid4

from core.audit_log import AuditLog


@dataclass
class Mission:
    mission_id: str
    name: str
    module: str
    payload: dict[str, Any]
    risk: str
    requires_approval: bool
    status: str
    created_at: str


class MissionControl:
    def __init__(self, audit_log: AuditLog | None = None) -> None:
        self.audit = audit_log or AuditLog()
        self.missions: dict[str, Mission] = {}
        self.handlers: dict[str, Any] = {}

    def register_handler(self, module: str, handler: Any) -> None:
        self.handlers[module] = handler

        self.audit.record(
            action="register_handler",
            status="completed",
            module="mission_control",
            details={"registered_module": module},
        )

    def create_mission(
        self,
        name: str,
        module: str,
        payload: dict[str, Any] | None = None,
        risk: str = "low",
        requires_approval: bool = False,
    ) -> Mission:
        mission = Mission(
            mission_id=str(uuid4()),
            name=name,
            module=module,
            payload=payload or {},
            risk=risk,
            requires_approval=requires_approval,
            status="pending_approval" if requires_approval else "queued",
            created_at=datetime.now().isoformat(timespec="seconds"),
        )

        self.missions[mission.mission_id] = mission

        self.audit.record(
            action="create_mission",
            status=mission.status,
            module="mission_control",
            risk=risk,
            requires_approval=requires_approval,
            details=asdict(mission),
        )

        return mission

    def approve(self, mission_id: str) -> Mission:
        mission = self._get_mission(mission_id)

        if not mission.requires_approval:
            raise ValueError("This mission does not require approval.")

        if mission.status != "pending_approval":
            raise ValueError(
                f"Mission cannot be approved from status: {mission.status}"
            )

        mission.status = "queued"

        self.audit.record(
            action="approve_mission",
            status="completed",
            module="mission_control",
            details={"mission_id": mission_id},
        )

        return mission

    def deny(self, mission_id: str) -> Mission:
        mission = self._get_mission(mission_id)

        if mission.status in {"completed", "failed", "denied"}:
            raise ValueError(
                f"Mission cannot be denied from status: {mission.status}"
            )

        mission.status = "denied"

        self.audit.record(
            action="deny_mission",
            status="completed",
            module="mission_control",
            details={"mission_id": mission_id},
        )

        return mission

    def execute(self, mission_id: str) -> Any:
        mission = self._get_mission(mission_id)

        if mission.status == "pending_approval":
            raise PermissionError("Mission requires Ella's approval.")

        if mission.status != "queued":
            raise ValueError(
                f"Mission cannot run from status: {mission.status}"
            )

        handler = self.handlers.get(mission.module)

        if handler is None:
            raise KeyError(
                f"No handler is registered for module: {mission.module}"
            )

        mission.status = "running"

        self.audit.record(
            action="execute_mission",
            status="running",
            module=mission.module,
            risk=mission.risk,
            details={"mission_id": mission_id, "name": mission.name},
        )

        try:
            result = handler(mission.payload)
            mission.status = "completed"

            self.audit.record(
                action="execute_mission",
                status="completed",
                module=mission.module,
                risk=mission.risk,
                details={
                    "mission_id": mission_id,
                    "name": mission.name,
                    "result": result,
                },
            )

            return result

        except Exception as error:
            mission.status = "failed"

            self.audit.record(
                action="execute_mission",
                status="failed",
                module=mission.module,
                risk=mission.risk,
                details={
                    "mission_id": mission_id,
                    "name": mission.name,
                    "error": str(error),
                },
            )

            raise

    def list_missions(self) -> list[Mission]:
        return list(self.missions.values())

    def _get_mission(self, mission_id: str) -> Mission:
        try:
            return self.missions[mission_id]
        except KeyError as error:
            raise KeyError(f"Unknown mission: {mission_id}") from error