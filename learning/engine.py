from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

from config.settings import CORRECTION_DATASET_DIRECTORY
from core.audit_log import AuditLog


@dataclass
class CorrectionRecord:
    situation: str
    incorrect_response: str
    corrected_response: str
    lesson: str
    created_at: str
    updated_at: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class LearningEngine:
    def __init__(
        self,
        memory: Any | None = None,
        knowledge: Any | None = None,
        audit_log: AuditLog | None = None,
        dataset_directory: Path | None = None,
    ) -> None:
        self.memory = memory
        self.knowledge = knowledge
        self.audit = audit_log or AuditLog()
        self.dataset_directory = (
            Path(dataset_directory)
            if dataset_directory is not None
            else CORRECTION_DATASET_DIRECTORY
        )
        self.dataset_directory.mkdir(parents=True, exist_ok=True)
        self.corrections_file = (
            self.dataset_directory
            / "kora_corrections.jsonl"
        )

    def learn_correction(
        self,
        situation: str,
        incorrect_response: str = "",
        corrected_response: str = "",
        lesson: str = "",
    ) -> dict[str, Any]:
        """Record something Ella taught.

        ``incorrect_response`` and ``lesson`` are optional because
        not every correction has them: ``/teach trigger |
        response`` knows the right answer and nothing about a
        wrong one. An empty field means "not recorded" and stays
        empty - a placeholder written here would be invented text
        in the file that becomes training data.

        ``/correct`` requires all four, but that is the command's
        rule, not this store's: it is enforced where the fields
        are asked for, so what it saves is unchanged.
        """

        situation = situation.strip()
        incorrect_response = (incorrect_response or "").strip()
        corrected_response = (corrected_response or "").strip()
        lesson = (lesson or "").strip()

        if not situation:
            raise ValueError("Situation cannot be empty.")

        if not corrected_response:
            raise ValueError("Corrected response cannot be empty.")

        now = datetime.now().isoformat(timespec="seconds")

        record = CorrectionRecord(
            situation=situation,
            incorrect_response=incorrect_response,
            corrected_response=corrected_response,
            lesson=lesson,
            created_at=now,
            updated_at=now,
        )

        self._append_record(record)
        self.audit.record(
            action="learn_correction",
            status="completed",
            module="learning",
            details={
                "situation": situation,
                "has_lesson": bool(lesson),
            },
        )
        return record.to_dict()

    def list_corrections(
        self,
        limit: int = 100,
    ) -> list[dict[str, Any]]:
        if not self.corrections_file.exists():
            return []

        lines = self.corrections_file.read_text(
            encoding="utf-8",
        ).splitlines()

        corrections: list[dict[str, Any]] = []

        for line in lines:
            try:
                record = json.loads(line)
            except json.JSONDecodeError:
                continue

            corrections.append(record)

        return list(reversed(corrections))[:limit]

    def correction_count(self) -> int:
        if not self.corrections_file.exists():
            return 0

        return len(
            self.corrections_file.read_text(
                encoding="utf-8",
            ).splitlines()
        )

    def _append_record(self, record: CorrectionRecord) -> None:
        with self.corrections_file.open(
            "a",
            encoding="utf-8",
        ) as file:
            file.write(json.dumps(record.to_dict()) + "\n")
