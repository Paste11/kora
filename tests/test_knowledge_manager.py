"""Unit tests for knowledge.manager.KnowledgeManager."""

from __future__ import annotations

from pathlib import Path

import pytest

from core.audit_log import AuditLog
from knowledge.graph import KnowledgeGraph
from knowledge.manager import KnowledgeManager


@pytest.fixture
def knowledge_manager(tmp_path: Path) -> KnowledgeManager:
    graph = KnowledgeGraph(database_path=tmp_path / "knowledge.db")
    audit = AuditLog(log_directory=tmp_path / "logs")
    manager = KnowledgeManager(graph=graph, audit_log=audit)
    yield manager
    graph.close()


def test_add_entity_persists_and_logs(knowledge_manager: KnowledgeManager) -> None:
    entity = knowledge_manager.add_entity(
        name="Ella",
        entity_type="person",
        description="Owner and creator of Project Kora.",
    )

    assert entity["name"] == "Ella"

    recent_audit = knowledge_manager.audit.read_recent(limit=1)
    assert recent_audit[0]["action"] == "add_entity"


def test_connect_creates_relationship(knowledge_manager: KnowledgeManager) -> None:
    relationship = knowledge_manager.connect(
        source_name="Ella",
        relationship_type="building",
        target_name="Project Kora",
        source_type="person",
        target_type="project",
    )

    assert relationship["source_name"] == "Ella"
    assert relationship["target_name"] == "Project Kora"


def test_search_finds_matching_entities(knowledge_manager: KnowledgeManager) -> None:
    knowledge_manager.add_entity(name="Project Kora", entity_type="project")

    results = knowledge_manager.search("Kora")

    assert len(results) == 1
    assert results[0]["name"] == "Project Kora"


def test_related_returns_outgoing_relationships_by_default(
    knowledge_manager: KnowledgeManager,
) -> None:
    knowledge_manager.connect(
        source_name="Ella",
        relationship_type="owns",
        target_name="Laptop",
    )

    results = knowledge_manager.related("Ella")

    assert len(results) == 1
    assert results[0]["target_name"] == "Laptop"


def test_entity_and_relationship_counts(
    knowledge_manager: KnowledgeManager,
) -> None:
    knowledge_manager.connect(
        source_name="Ella",
        relationship_type="owns",
        target_name="Laptop",
    )

    assert knowledge_manager.entity_count() == 2
    assert knowledge_manager.relationship_count() == 1
