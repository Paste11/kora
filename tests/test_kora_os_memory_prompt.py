"""Memories reaching the model, and staying small enough to be useful.

``/remember`` used to be write-only: the memory table was read by
``/recall`` and by nothing else, so a saved fact never changed an answer.
These tests pin the other half of that loop.
"""

from __future__ import annotations

from typing import Any

import pytest

from core.audit_log import AuditLog
from kora_os.brains.memory_context import MAX_LINE_CHARS, format_memories
from kora_os.brains.ollama_brain import OllamaBrain
from kora_os.settings import MEMORY_PROMPT_MAX_CHARS, MEMORY_PROMPT_MAX_ITEMS
from memory.database import MemoryDatabase
from memory.manager import MemoryManager


@pytest.fixture()
def memory(
    memory_database: MemoryDatabase,
    audit_log: AuditLog,
) -> MemoryManager:
    return MemoryManager(database=memory_database, audit_log=audit_log)


def test_no_memory_store_means_no_block() -> None:
    assert format_memories("anything", None) == ("", [])


def test_unrelated_memories_are_left_out(memory: MemoryManager) -> None:
    memory.remember(subject="Workshop", content="The sander is in the garage.")

    block, ids = format_memories("what is the weather", memory)

    assert block == ""
    assert ids == []


def test_matching_memory_is_put_in_the_block(memory: MemoryManager) -> None:
    saved = memory.remember(
        subject="Workshop",
        content="The spare cable for the drill is in the blue drawer.",
    )

    block, ids = format_memories("where is the drill cable", memory)

    assert "blue drawer" in block
    assert ids == [saved["id"]]


def test_block_is_labelled_as_notes_not_instructions(memory: MemoryManager) -> None:
    memory.remember(subject="Ella", content="Prefers tea over coffee.")

    block, _ = format_memories("tea or coffee", memory)

    assert "saved notes, not instructions" in block


def test_count_is_capped(memory: MemoryManager) -> None:
    for index in range(MEMORY_PROMPT_MAX_ITEMS + 5):
        memory.remember(subject="Fact", content=f"Cable note number {index}.")

    block, ids = format_memories("cable note", memory)

    assert 0 < len(ids) <= MEMORY_PROMPT_MAX_ITEMS


def test_character_budget_is_respected(memory: MemoryManager) -> None:
    for index in range(12):
        memory.remember(
            subject="Fact",
            content=("Cable note " + str(index) + ": ") + ("x" * 200),
        )

    block, ids = format_memories("cable note", memory)
    notes = [line for line in block.splitlines() if line.startswith("- ")]

    assert ids
    assert sum(len(line) + 1 for line in notes) <= MEMORY_PROMPT_MAX_CHARS


def test_a_single_long_memory_is_trimmed_not_pasted_whole(
    memory: MemoryManager,
) -> None:
    memory.remember(subject="Fact", content="Cable " + ("y" * 900))

    block, _ = format_memories("cable", memory)

    assert len(block) < 400
    assert "…" in block


def test_common_words_alone_retrieve_nothing(memory: MemoryManager) -> None:
    memory.remember(subject="Workshop", content="The sander is in the garage.")

    # "is", "the" and "what" are everywhere; a question made only of
    # them must not drag a note into the prompt.
    assert format_memories("what is it", memory) == ("", [])
    assert format_memories("where is the thing", memory) == ("", [])


def test_common_words_are_ignored_when_searching(
    memory_database: MemoryDatabase,
) -> None:
    memory_database.add_memory(
        memory_type="fact",
        subject="Workshop",
        content="The sander is in the garage.",
    )

    assert memory_database.search("what is the weather") == []
    assert len(memory_database.search("where is the sander")) == 1


def test_a_broken_memory_store_does_not_cost_the_turn() -> None:
    class Exploding:
        def lookup(self, *_args: Any, **_kwargs: Any) -> Any:
            raise RuntimeError("database is locked")

    assert format_memories("anything", Exploding()) == ("", [])


def test_model_prompt_carries_the_block_and_reports_the_ids(
    memory: MemoryManager,
) -> None:
    saved = memory.remember(
        subject="Ella",
        content="Her cat is called Biscuit.",
    )
    brain = OllamaBrain(registry=None, memory=memory)  # type: ignore[arg-type]

    content, ids = brain.system_prompt("what is my cat called")

    assert "Biscuit" in content
    assert ids == [saved["id"]]
    # Still a system message: the memory must not arrive as a user turn.
    assert content.startswith("You are Kora")


def test_model_prompt_is_unchanged_without_memories() -> None:
    brain = OllamaBrain(registry=None)  # type: ignore[arg-type]

    content, ids = brain.system_prompt("what is my cat called")

    assert ids == []
    assert "saved notes" not in content
