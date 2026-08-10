"""Unit tests for knowledge.graph.KnowledgeGraph."""

from __future__ import annotations

import pytest

from knowledge.graph import KnowledgeGraph


def test_add_entity_creates_new_entity(knowledge_graph: KnowledgeGraph) -> None:
    entity = knowledge_graph.add_entity(
        name="Ella",
        entity_type="person",
        description="Owner and creator of Project Kora.",
    )

    assert entity["name"] == "Ella"
    assert entity["entity_type"] == "person"
    assert entity["active"] is True


def test_add_entity_is_idempotent_for_same_name_and_type(
    knowledge_graph: KnowledgeGraph,
) -> None:
    first = knowledge_graph.add_entity(name="Ella", entity_type="person")
    second = knowledge_graph.add_entity(name="Ella", entity_type="person")

    assert first["id"] == second["id"]


def test_add_entity_rejects_empty_name(knowledge_graph: KnowledgeGraph) -> None:
    with pytest.raises(ValueError):
        knowledge_graph.add_entity(name="   ", entity_type="person")


def test_add_entity_rejects_empty_type(knowledge_graph: KnowledgeGraph) -> None:
    with pytest.raises(ValueError):
        knowledge_graph.add_entity(name="Ella", entity_type="   ")


def test_find_entity_is_case_insensitive(knowledge_graph: KnowledgeGraph) -> None:
    knowledge_graph.add_entity(name="Ella", entity_type="person")

    found = knowledge_graph.find_entity("ELLA")

    assert found is not None
    assert found["name"] == "Ella"


def test_add_relationship_creates_entities_and_link(
    knowledge_graph: KnowledgeGraph,
) -> None:
    relationship = knowledge_graph.add_relationship(
        source_name="Ella",
        relationship_type="building",
        target_name="Project Kora",
        source_type="person",
        target_type="project",
    )

    assert relationship["source_name"] == "Ella"
    assert relationship["relationship_type"] == "building"
    assert relationship["target_name"] == "Project Kora"
    assert knowledge_graph.count_entities() == 2


def test_add_relationship_rejects_invalid_confidence(
    knowledge_graph: KnowledgeGraph,
) -> None:
    with pytest.raises(ValueError):
        knowledge_graph.add_relationship(
            source_name="Ella",
            relationship_type="building",
            target_name="Project Kora",
            confidence=1.5,
        )


def test_add_relationship_is_idempotent(knowledge_graph: KnowledgeGraph) -> None:
    first = knowledge_graph.add_relationship(
        source_name="Ella",
        relationship_type="owns",
        target_name="Laptop",
    )
    second = knowledge_graph.add_relationship(
        source_name="Ella",
        relationship_type="owns",
        target_name="Laptop",
    )

    assert first["id"] == second["id"]
    assert knowledge_graph.count_relationships() == 1


def test_related_to_outgoing_direction(knowledge_graph: KnowledgeGraph) -> None:
    knowledge_graph.add_relationship(
        source_name="Ella",
        relationship_type="owns",
        target_name="Laptop",
    )

    results = knowledge_graph.related_to("Ella", direction="outgoing")

    assert len(results) == 1
    assert results[0]["target_name"] == "Laptop"


def test_related_to_incoming_direction(knowledge_graph: KnowledgeGraph) -> None:
    knowledge_graph.add_relationship(
        source_name="Ella",
        relationship_type="owns",
        target_name="Laptop",
    )

    results = knowledge_graph.related_to("Laptop", direction="incoming")

    assert len(results) == 1
    assert results[0]["source_name"] == "Ella"


def test_related_to_both_directions(knowledge_graph: KnowledgeGraph) -> None:
    knowledge_graph.add_relationship(
        source_name="Ella",
        relationship_type="owns",
        target_name="Laptop",
    )
    knowledge_graph.add_relationship(
        source_name="Desktop",
        relationship_type="planned_for",
        target_name="Ella",
    )

    results = knowledge_graph.related_to("Ella", direction="both")

    assert len(results) == 2


def test_related_to_unknown_entity_returns_empty_list(
    knowledge_graph: KnowledgeGraph,
) -> None:
    assert knowledge_graph.related_to("Nobody") == []


def test_related_to_invalid_direction_raises_value_error(
    knowledge_graph: KnowledgeGraph,
) -> None:
    knowledge_graph.add_entity(name="Ella", entity_type="person")

    with pytest.raises(ValueError):
        knowledge_graph.related_to("Ella", direction="sideways")


def test_remove_relationship_deactivates_it(knowledge_graph: KnowledgeGraph) -> None:
    relationship = knowledge_graph.add_relationship(
        source_name="Ella",
        relationship_type="owns",
        target_name="Laptop",
    )

    knowledge_graph.remove_relationship(relationship["id"])

    assert knowledge_graph.related_to("Ella", direction="outgoing") == []


def test_remove_relationship_missing_id_raises_key_error(
    knowledge_graph: KnowledgeGraph,
) -> None:
    with pytest.raises(KeyError):
        knowledge_graph.remove_relationship(99999)


def test_count_entities_and_relationships(knowledge_graph: KnowledgeGraph) -> None:
    knowledge_graph.add_relationship(
        source_name="Ella",
        relationship_type="owns",
        target_name="Laptop",
    )

    assert knowledge_graph.count_entities() == 2
    assert knowledge_graph.count_relationships() == 1
