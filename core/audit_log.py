from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path
from typing import Any

from config.settings import LOG_DIRECTORY


class AuditLog:
    def __init__(self, log_directory: Path = LOG_DIRECTORY):
        self.log_directory = Path(log_directory)
        self.log_directory.mkdir(parents=True, exist_ok=True)

        self.log_file = self.log_directory / "kora_activity.jsonl"

    def record(
        self,
        action: str,
        status: str,
        module: str,
        details: dict[str, Any] | None = None,
        risk: str = "low",
        requires_approval: bool = False,
    ) -> dict[str, Any]:
        entry = {
            "timestamp": datetime.now().isoformat(timespec="seconds"),
            "action": action,
            "status": status,
            "module": module,
            "risk": risk,
            "requires_approval": requires_approval,
            "details": details or {},
        }

        with self.log_file.open("a", encoding="utf-8") as file:
            file.write(json.dumps(entry) + "\n")

        return entry

    def read_recent(self, limit: int = 20) -> list[dict[str, Any]]:
        if not self.log_file.exists():
            return []

        lines = self.log_file.read_text(encoding="utf-8").splitlines()
        recent_lines = lines[-limit:]

        entries: list[dict[str, Any]] = []

        for line in recent_lines:
            try:
                entries.append(json.loads(line))
            except json.JSONDecodeError:
                continue

        return entries