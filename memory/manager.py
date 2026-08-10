from __future__ import annotations

from typing import Any

from core.audit_log import AuditLog
from memory.database import MemoryDatabase


class MemoryManager:
    def __init__(
        self,
        database: MemoryDatabase | None = None,
        audit_log: AuditLog | None = None,
    ) -> None:
        self.database = database or MemoryDatabase()
        self.audit = audit_log or AuditLog()

    def remember(
        self,
        subject: str,
        content: str,
        memory_type: str = "fact",
        scope: str = "global",
        importance: int = 5,
        confidence: float = 1.0,
        metadata: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        memory_id = self.database.add_memory(
            memory_type=memory_type,
            subject=subject,
            content=content,
            scope=scope,
            importance=importance,
            confidence=confidence,
            metadata=metadata,
        )

        memory = self.database.get_memory(memory_id)

        self.audit.record(
            action="remember",
            status="completed",
            module="memory",
            details={
                "memory_id": memory_id,
                "memory_type": memory_type,
                "subject": subject,
                "scope": scope,
            },
        )

        if memory is None:
            raise RuntimeError("Memory was saved but could not be loaded.")

        return memory

    def recall(
        self,
        query: str,
        memory_type: str | None = None,
        scope: str | None = None,
        limit: int = 10,
    ) -> list[dict[str, Any]]:
        results = self.database.search(
            query=query,
            memory_type=memory_type,
            scope=scope,
            limit=limit,
        )

        self.audit.record(
            action="recall",
            status="completed",
            module="memory",
            details={
                "query": query,
                "results": len(results),
            },
        )

        return results

    def correct(
        self,
        memory_id: int,
        corrected_content: str,
        importance: int | None = None,
    ) -> dict[str, Any]:
        self.database.update_memory(
            memory_id=memory_id,
            content=corrected_content,
            importance=importance,
            confidence=1.0,
        )

        memory = self.database.get_memory(memory_id)

        self.audit.record(
            action="correct_memory",
            status="completed",
            module="memory",
            details={"memory_id": memory_id},
        )

        if memory is None:
            raise RuntimeError("Corrected memory could not be loaded.")

        return memory

    def forget(self, memory_id: int) -> None:
        self.database.forget_memory(memory_id)

        self.audit.record(
            action="forget",
            status="completed",
            module="memory",
            details={"memory_id": memory_id},
        )

    def recent(self, limit: int = 20) -> list[dict[str, Any]]:
        return self.database.list_recent(limit=limit)

    def count(self) -> int:
        return self.database.count_active()
