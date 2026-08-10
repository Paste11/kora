"""Unit tests for memory.manager.MemoryManager."""

from __future__ import annotations

from pathlib import Path

import pytest

from core.audit_log import AuditLog
from memory.database import MemoryDatabase
from memory.manager import MemoryManager


@pytest.fixture
def memory_manager(tmp_path: Path) -> MemoryManager:
    database = MemoryDatabase(database_path=tmp_path / "memory.db")
    audit = AuditLog(log_directory=tmp_path / "logs")
    manager = MemoryManager(database=database, audit_log=audit)
    yield manager
    database.close()


def test_remember_persists_and_logs_audit_entry(
    memory_manager: MemoryManager,
) -> None:
    memory = memory_manager.remember(
        subject="Ella",
        content="Ella wants Kora to call her Ella.",
        memory_type="preference",
        importance=10,
    )

    assert memory["subject"] == "Ella"
    assert memory["importance"] == 10

    recent_audit = memory_manager.audit.read_recent(limit=1)
    assert recent_audit[0]["action"] == "remember"


def test_recall_finds_remembered_information(
    memory_manager: MemoryManager,
) -> None:
    memory_manager.remember(subject="Ella", content="Loves productive gremlins.")

    results = memory_manager.recall("gremlins")

    assert len(results) == 1
    assert "gremlins" in results[0]["content"]


def test_correct_updates_existing_memory(memory_manager: MemoryManager) -> None:
    memory = memory_manager.remember(subject="Ella", content="Wrong content.")

    corrected = memory_manager.correct(
        memory_id=memory["id"],
        corrected_content="Right content.",
        importance=9,
    )

    assert corrected["content"] == "Right content."
    assert corrected["importance"] == 9
    assert corrected["confidence"] == 1.0


def test_forget_deactivates_memory(memory_manager: MemoryManager) -> None:
    memory = memory_manager.remember(subject="Ella", content="Temporary fact.")

    memory_manager.forget(memory["id"])

    assert memory_manager.recall("Temporary") == []


def test_count_reflects_active_memories(memory_manager: MemoryManager) -> None:
    memory_manager.remember(subject="Ella", content="First fact.")
    second = memory_manager.remember(subject="Ella", content="Second fact.")

    assert memory_manager.count() == 2

    memory_manager.forget(second["id"])

    assert memory_manager.count() == 1


def test_recent_returns_most_recently_updated_first(
    memory_manager: MemoryManager,
) -> None:
    memory_manager.remember(subject="Ella", content="Older fact.")
    memory_manager.remember(subject="Ella", content="Newer fact.")

    recent = memory_manager.recent(limit=1)

    assert recent[0]["content"] == "Newer fact."
