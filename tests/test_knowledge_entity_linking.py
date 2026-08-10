"""Relationships must attach to the entity that already exists.

Entities are unique on ``(name, entity_type)``, which is correct - "Kora
the assistant" and "Kora the project" are two things. But relationships
are written by *name*, and the old default of ``entity_type="concept"``
meant connecting a fact to "Kora" silently created a second, empty Kora
and pointed the relationship at that one, orphaning the entity that held
the description.

That is the "separate disconnected knowledge system" failure: the graph
still answers, it is just answering about a different node than the one
carrying the facts.
"""

from __future__ import annotations

import pytest

from knowledge.graph import KnowledgeGraph


@pytest.fixture
def graph(tmp_path):
    graph = KnowledgeGraph(database_path=tmp_path / "knowledge.db")
    yield graph
    graph.close()


def test_linking_by_name_reuses_an_existing_typed_entity(graph):
    """The bug: connecting to 'Kora' used to create a second 'Kora'."""

    original = graph.add_entity(
        name="Kora",
        entity_type="assistant",
        description="Ella's local assistant",
    )

    graph.add_relationship(
        source_name="Kora",
        relationship_type="built_by",
        target_name="Ella",
    )

    matches = graph.search_entities("Kora")
    koras = [entity for entity in matches if entity["name"] == "Kora"]

    assert len(koras) == 1, "a duplicate Kora was created"
    assert koras[0]["id"] == original["id"]
    assert koras[0]["description"] == "Ella's local assistant"


def test_the_relationship_points_at_the_entity_holding_the_facts(graph):
    original = graph.add_entity(
        name="Kora", entity_type="assistant", description="the real one"
    )

    relationship = graph.add_relationship(
        source_name="Kora",
        relationship_type="runs_on",
        target_name="laptop",
    )

    assert relationship["source_name"] == "Kora"
    assert relationship["source_type"] == "assistant"

    related = graph.related_to(entity_name="Kora")
    assert [item["target_name"] for item in related] == ["laptop"]
    assert original["entity_type"] == "assistant"


def test_an_explicit_type_is_still_honoured(graph):
    """Passing a type is the caller saying which entity they mean."""

    graph.add_entity(name="Kora", entity_type="assistant")

    graph.add_relationship(
        source_name="Kora",
        relationship_type="named_after",
        target_name="Kora",
        source_type="project",
        target_type="assistant",
    )

    types = sorted(
        entity["entity_type"]
        for entity in graph.search_entities("Kora")
        if entity["name"] == "Kora"
    )

    assert types == ["assistant", "project"]


def test_an_unknown_name_is_created_as_a_concept(graph):
    graph.add_relationship(
        source_name="Thing",
        relationship_type="relates_to",
        target_name="Other",
    )

    entity = graph.find_entity(name="Thing")

    assert entity is not None
    assert entity["entity_type"] == "concept"


def test_repeated_links_do_not_multiply_entities(graph):
    graph.add_entity(name="Kora", entity_type="assistant")

    for target in ("Ella", "laptop", "Ella"):
        graph.add_relationship(
            source_name="Kora", relationship_type="knows", target_name=target
        )

    koras = [e for e in graph.search_entities("Kora") if e["name"] == "Kora"]
    ellas = [e for e in graph.search_entities("Ella") if e["name"] == "Ella"]

    assert len(koras) == 1
    assert len(ellas) == 1


def test_duplicate_relationships_are_not_stored_twice(graph):
    first = graph.add_relationship(
        source_name="Kora", relationship_type="built_by", target_name="Ella"
    )
    second = graph.add_relationship(
        source_name="Kora", relationship_type="built_by", target_name="Ella"
    )

    assert first["id"] == second["id"]
    assert graph.count_relationships() == 1


def test_name_matching_is_case_insensitive(graph):
    graph.add_entity(name="Kora", entity_type="assistant")

    graph.add_relationship(
        source_name="kora", relationship_type="built_by", target_name="Ella"
    )

    koras = [e for e in graph.search_entities("Kora") if e["name"].lower() == "kora"]

    assert len(koras) == 1
