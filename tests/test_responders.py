"""Unit tests for the deterministic responder handlers in brain.responders."""

from __future__ import annotations

from pathlib import Path

import pytest

from brain.responders import (
    respond_farewell,
    respond_good_morning,
    respond_greeting,
    respond_identity,
    respond_memory_query,
    respond_thanks,
)
from core.audit_log import AuditLog
from knowledge.graph import KnowledgeGraph
from knowledge.manager import KnowledgeManager
from memory.database import MemoryDatabase
from memory.manager import MemoryManager
from personality.profile import Personality


@pytest.fixture
def personality() -> Personality:
    return Personality(user_name="Ella")


def test_respond_greeting_uses_user_name(personality: Personality) -> None:
    assert "Ella" in respond_greeting(personality)


def test_respond_good_morning_uses_user_name(personality: Personality) -> None:
    assert "Ella" in respond_good_morning(personality)


def test_respond_thanks_uses_user_name(personality: Personality) -> None:
    assert "Ella" in respond_thanks(personality)


def test_respond_farewell_uses_user_name(personality: Personality) -> None:
    assert "Ella" in respond_farewell(personality)


def test_respond_identity_falls_back_without_knowledge(
    personality: Personality,
) -> None:
    response = respond_identity(personality, knowledge=None)

    assert "Kora" in response
    assert "Ella" in response


def test_respond_identity_uses_knowledge_graph_when_available(
    personality: Personality,
    tmp_path: Path,
) -> None:
    audit = AuditLog(log_directory=tmp_path / "logs")
    knowledge = KnowledgeManager(
        graph=KnowledgeGraph(database_path=tmp_path / "knowledge.db"),
        audit_log=audit,
    )

    knowledge.add_entity(
        name="Kora",
        entity_type="person",
        description="Kora is Ella's local AI operating system partner.",
    )

    response = respond_identity(personality, knowledge)

    assert response == "Kora is Ella's local AI operating system partner."


def test_respond_memory_query_honest_when_empty(
    personality: Personality,
    tmp_path: Path,
) -> None:
    audit = AuditLog(log_directory=tmp_path / "logs")
    memory = MemoryManager(
        database=MemoryDatabase(database_path=tmp_path / "memory.db"),
        audit_log=audit,
    )

    response, memory_ids = respond_memory_query(personality, memory)

    assert "don't have any memories" in response
    assert memory_ids == []


def test_respond_memory_query_deduplicates_and_formats(
    personality: Personality,
    tmp_path: Path,
) -> None:
    audit = AuditLog(log_directory=tmp_path / "logs")
    memory = MemoryManager(
        database=MemoryDatabase(database_path=tmp_path / "memory.db"),
        audit_log=audit,
    )

    memory.remember(
        subject="Ella",
        content="Ella wants Kora to call her Ella.",
        importance=10,
    )
    memory.remember(
        subject="Ella",
        content="Ella wants Kora to call her Ella.",
        importance=5,
    )
    memory.remember(
        subject="Ella",
        content="Ella is building Project Kora.",
        importance=8,
    )

    response, memory_ids = respond_memory_query(personality, memory)

    assert response.count("Ella wants Kora to call her Ella.") == 1
    assert "Ella is building Project Kora." in response
    assert response.startswith("I remember that:")
    assert len(memory_ids) == 2
