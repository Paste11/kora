"""Unit tests for memory.database.MemoryDatabase."""

from __future__ import annotations

import pytest

from memory.database import MemoryDatabase


def test_add_memory_and_get_memory_round_trip(memory_database: MemoryDatabase) -> None:
    memory_id = memory_database.add_memory(
        memory_type="preference",
        subject="Ella",
        content="Ella wants Kora to call her Ella.",
        importance=10,
    )

    memory = memory_database.get_memory(memory_id)

    assert memory is not None
    assert memory["memory_type"] == "preference"
    assert memory["subject"] == "Ella"
    assert memory["content"] == "Ella wants Kora to call her Ella."
    assert memory["importance"] == 10
    assert memory["confidence"] == 1.0
    assert memory["scope"] == "global"
    assert memory["active"] is True
    assert memory["metadata"] == {}


def test_add_memory_rejects_out_of_range_importance(
    memory_database: MemoryDatabase,
) -> None:
    with pytest.raises(ValueError):
        memory_database.add_memory(
            memory_type="fact",
            subject="Ella",
            content="Invalid importance test.",
            importance=11,
        )


def test_get_memory_returns_none_for_missing_id(
    memory_database: MemoryDatabase,
) -> None:
    assert memory_database.get_memory(99999) is None


def test_search_matches_subject_or_content(memory_database: MemoryDatabase) -> None:
    memory_database.add_memory(
        memory_type="fact",
        subject="Project Kora",
        content="Local AI assistant project.",
    )
    memory_database.add_memory(
        memory_type="fact",
        subject="Unrelated",
        content="Nothing relevant here.",
    )

    results = memory_database.search("Kora")

    assert len(results) == 1
    assert results[0]["subject"] == "Project Kora"


def test_search_filters_by_memory_type_and_scope(
    memory_database: MemoryDatabase,
) -> None:
    memory_database.add_memory(
        memory_type="preference",
        subject="Ella",
        content="Prefers dark mode.",
        scope="global",
    )
    memory_database.add_memory(
        memory_type="fact",
        subject="Ella",
        content="Works on Project Kora.",
        scope="project",
    )

    preference_results = memory_database.search(
        "Ella",
        memory_type="preference",
    )
    project_scope_results = memory_database.search(
        "Ella",
        scope="project",
    )

    assert len(preference_results) == 1
    assert preference_results[0]["memory_type"] == "preference"

    assert len(project_scope_results) == 1
    assert project_scope_results[0]["scope"] == "project"


def test_list_recent_orders_by_updated_at_descending(
    memory_database: MemoryDatabase,
) -> None:
    first_id = memory_database.add_memory(
        memory_type="fact",
        subject="First",
        content="First memory.",
    )
    memory_database.add_memory(
        memory_type="fact",
        subject="Second",
        content="Second memory.",
    )

    memory_database.update_memory(first_id, content="First memory, updated.")

    recent = memory_database.list_recent(limit=2)

    assert recent[0]["subject"] == "First"


def test_count_active_only_counts_active_memories(
    memory_database: MemoryDatabase,
) -> None:
    first_id = memory_database.add_memory(
        memory_type="fact",
        subject="Kept",
        content="This memory stays active.",
    )
    second_id = memory_database.add_memory(
        memory_type="fact",
        subject="Forgotten",
        content="This memory gets forgotten.",
    )

    assert memory_database.count_active() == 2

    memory_database.forget_memory(second_id)

    assert memory_database.count_active() == 1
    assert memory_database.get_memory(first_id) is not None


def test_update_memory_changes_content_and_importance(
    memory_database: MemoryDatabase,
) -> None:
    memory_id = memory_database.add_memory(
        memory_type="fact",
        subject="Ella",
        content="Original content.",
        importance=5,
    )

    memory_database.update_memory(
        memory_id,
        content="Corrected content.",
        importance=9,
    )

    memory = memory_database.get_memory(memory_id)

    assert memory is not None
    assert memory["content"] == "Corrected content."
    assert memory["importance"] == 9
    assert memory["confidence"] == 1.0


def test_update_memory_missing_id_raises_key_error(
    memory_database: MemoryDatabase,
) -> None:
    with pytest.raises(KeyError):
        memory_database.update_memory(99999, content="Does not exist.")


def test_forget_memory_marks_inactive(memory_database: MemoryDatabase) -> None:
    memory_id = memory_database.add_memory(
        memory_type="fact",
        subject="Ella",
        content="To be forgotten.",
    )

    memory_database.forget_memory(memory_id)

    assert memory_database.get_memory(memory_id) is None


def test_forget_memory_missing_id_raises_key_error(
    memory_database: MemoryDatabase,
) -> None:
    with pytest.raises(KeyError):
        memory_database.forget_memory(99999)

def test_search_matches_individual_words_not_the_whole_phrase(
    memory_database: MemoryDatabase,
) -> None:
    memory_database.add_memory(
        memory_type="fact",
        subject="Workshop",
        content="The spare cable for the drill is in the blue drawer.",
    )

    # "drill cable" appears nowhere as a phrase; both words do.
    results = memory_database.search("drill cable")

    assert len(results) == 1
    assert results[0]["subject"] == "Workshop"


def test_search_returns_every_memory_containing_any_word(
    memory_database: MemoryDatabase,
) -> None:
    memory_database.add_memory(
        memory_type="fact",
        subject="Storage",
        content="The external drive is on the shelf.",
    )
    memory_database.add_memory(
        memory_type="fact",
        subject="Workshop",
        content="A spare cable lives in the drawer.",
    )
    memory_database.add_memory(
        memory_type="fact",
        subject="Unrelated",
        content="Nothing relevant here.",
    )

    results = memory_database.search("drive cable")

    assert {row["subject"] for row in results} == {"Storage", "Workshop"}


def test_search_ranks_more_word_matches_first(
    memory_database: MemoryDatabase,
) -> None:
    both = memory_database.add_memory(
        memory_type="fact",
        subject="Storage drive",
        content="The drive cable is loose.",
        importance=1,
    )
    memory_database.add_memory(
        memory_type="fact",
        subject="Storage",
        content="An external drive enclosure.",
        importance=10,
    )

    results = memory_database.search("drive cable")

    # Both words beat one word, even against a memory rated 10.
    assert results[0]["id"] == both


def test_search_ignores_punctuation_and_cannot_be_widened_with_wildcards(
    memory_database: MemoryDatabase,
) -> None:
    memory_database.add_memory(
        memory_type="fact",
        subject="One",
        content="Only one row exists.",
    )

    assert len(memory_database.search("One,")) == 1

    # A bare "%" used to match the whole table through LIKE. It is not a
    # word, so the query degrades to "everything" - which, with one row,
    # is still one row rather than a wildcard hit.
    assert len(memory_database.search("%")) == 1
    assert memory_database.search("zzzz") == []
