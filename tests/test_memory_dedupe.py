"""Saving the same fact twice should keep one copy."""

from __future__ import annotations

import json

import pytest

from core.audit_log import AuditLog
from memory.database import MemoryDatabase
from memory.manager import MemoryManager


@pytest.fixture()
def memory(
    memory_database: MemoryDatabase,
    audit_log: AuditLog,
) -> MemoryManager:
    return MemoryManager(database=memory_database, audit_log=audit_log)


def test_identical_fact_is_saved_once(memory: MemoryManager) -> None:
    first = memory.remember(subject="Ella", content="Prefers tea over coffee.")
    second = memory.remember(subject="Ella", content="Prefers tea over coffee.")

    assert second["id"] == first["id"]
    assert memory.count() == 1


def test_case_and_whitespace_do_not_make_a_new_fact(memory: MemoryManager) -> None:
    first = memory.remember(subject="Ella", content="Prefers tea over coffee.")
    second = memory.remember(
        subject="  ella ",
        content="prefers   tea over coffee",
    )

    assert second["id"] == first["id"]
    assert memory.count() == 1


def test_trailing_punctuation_does_not_make_a_new_fact(
    memory: MemoryManager,
) -> None:
    first = memory.remember(subject="Ella", content="Prefers tea over coffee")
    second = memory.remember(subject="Ella", content="Prefers tea over coffee.")

    assert second["id"] == first["id"]
    assert memory.count() == 1


def test_a_one_word_difference_is_a_different_fact(memory: MemoryManager) -> None:
    memory.remember(subject="Ella", content="Prefers tea.")
    memory.remember(subject="Ella", content="Prefers coffee.")

    assert memory.count() == 2


def test_a_near_identical_sentence_is_merged(memory: MemoryManager) -> None:
    first = memory.remember(
        subject="Workshop",
        content="The spare cable for the drill is in the blue drawer.",
    )
    second = memory.remember(
        subject="Workshop",
        content="The spare cable for the drill is in the blue draw.",
    )

    assert second["id"] == first["id"]
    assert memory.count() == 1


def test_the_same_content_under_another_subject_is_kept(
    memory: MemoryManager,
) -> None:
    memory.remember(subject="Ella", content="Likes the window open.")
    memory.remember(subject="Workshop", content="Likes the window open.")

    assert memory.count() == 2


def test_duplicates_are_recorded_in_the_audit_log(
    memory: MemoryManager,
    audit_log: AuditLog,
) -> None:
    memory.remember(subject="Ella", content="Prefers tea over coffee.")
    memory.remember(subject="Ella", content="Prefers tea over coffee.")

    entries = [
        json.loads(line)
        for line in audit_log.log_file.read_text(encoding="utf-8").splitlines()
    ]

    assert any(entry["action"] == "remember_duplicate" for entry in entries)


def test_lookup_does_not_audit_a_recall(memory: MemoryManager, audit_log: AuditLog) -> None:
    memory.remember(subject="Ella", content="Prefers tea over coffee.")

    memory.lookup("tea")

    entries = [
        json.loads(line)
        for line in audit_log.log_file.read_text(encoding="utf-8").splitlines()
    ]

    assert not any(entry["action"] == "recall" for entry in entries)
