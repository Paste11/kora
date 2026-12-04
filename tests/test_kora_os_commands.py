"""Unit tests for the slash commands the chat window can drive.

The point of these tests is the window: /teach, /correct, /remember and
/recall used to exist only in the CLI, so a command typed into the chat
box reached the model as a prompt. Here each one goes through the same
object the websocket handler and /api/chat call.
"""

from __future__ import annotations

import pytest

from core.audit_log import AuditLog
from kora_os.commands import ChatCommands
from learning.engine import LearningEngine
from memory.database import MemoryDatabase
from memory.manager import MemoryManager


@pytest.fixture()
def commands(
    memory_database: MemoryDatabase,
    learning_engine: LearningEngine,
    audit_log: AuditLog,
) -> ChatCommands:
    return ChatCommands(
        memory=MemoryManager(database=memory_database, audit_log=audit_log),
        learning=learning_engine,
        audit=audit_log,
    )


def test_ordinary_chat_is_not_a_command(commands: ChatCommands) -> None:
    assert commands.handle("how are you today?") is None


def test_remember_saves_and_recall_finds_it(commands: ChatCommands) -> None:
    saved = commands.handle("/remember Ella | Prefers tea over coffee")

    assert saved is not None
    assert saved.command == "/remember"
    assert saved.text.startswith("Saved memory #")

    found = commands.handle("/recall tea")

    assert found is not None
    assert "Prefers tea over coffee" in found.text


def test_remembering_the_same_fact_twice_keeps_one(
    commands: ChatCommands,
    memory_database: MemoryDatabase,
) -> None:
    commands.handle("/remember Ella | Prefers tea over coffee")
    again = commands.handle("/remember Ella | prefers tea over coffee.")

    assert again is not None
    assert "already knew" in again.text
    assert memory_database.count_active() == 1


def test_recall_matches_each_word_on_its_own(commands: ChatCommands) -> None:
    commands.handle("/remember Workshop | The spare cable is in the blue drawer")

    # Neither word appears in the memory as a phrase; both are present
    # separately, which is exactly the case phrase search missed.
    found = commands.handle("/recall drill cable")

    assert found is not None
    assert "spare cable" in found.text


def test_recall_reports_when_nothing_matches(commands: ChatCommands) -> None:
    found = commands.handle("/recall submarine")

    assert found is not None
    assert found.text == "I found no matching memories."


def test_teach_saves_the_correction_the_local_brain_reads(
    commands: ChatCommands,
    learning_engine: LearningEngine,
) -> None:
    result = commands.handle("/teach hello | Hi Ella. How are you today?")

    assert result is not None
    assert "from now on" in result.text

    stored = learning_engine.list_corrections()

    assert stored[-1]["situation"] == "hello"
    assert stored[-1]["corrected_response"] == "Hi Ella. How are you today?"
    # Nothing she did not type: no placeholder wrong answer, no invented
    # lesson for the corpus builder to pick up.
    assert stored[-1]["incorrect_response"] == ""
    assert stored[-1]["lesson"] == ""


def test_correct_requires_all_four_fields(
    commands: ChatCommands,
    learning_engine: LearningEngine,
) -> None:
    result = commands.handle("/correct hello | hi")

    assert result is not None
    assert "need 4" in result.text
    assert learning_engine.list_corrections() == []


def test_correct_still_refuses_a_blank_wrong_answer(
    commands: ChatCommands,
    learning_engine: LearningEngine,
) -> None:
    """Relaxing the store for /teach must not loosen /correct."""

    result = commands.handle("/correct hello |   | hi | Greet her warmly.")

    assert result is not None
    assert "cannot be empty" in result.text
    assert learning_engine.list_corrections() == []


def test_correct_saves_with_the_lesson(
    commands: ChatCommands,
    learning_engine: LearningEngine,
) -> None:
    result = commands.handle(
        "/correct hello | hi | Hi Ella. How are you today? | Greet her warmly."
    )

    assert result is not None
    assert "include it in my future training corpus" in result.text

    stored = learning_engine.list_corrections()[-1]

    assert stored["corrected_response"] == "Hi Ella. How are you today?"
    assert stored["lesson"] == "Greet her warmly."


def test_commands_are_case_insensitive(commands: ChatCommands) -> None:
    result = commands.handle("/HELP")

    assert result is not None
    assert "/teach" in result.text


def test_unknown_command_lists_what_exists(commands: ChatCommands) -> None:
    result = commands.handle("/forget everything")

    assert result is not None
    assert "/recall" in result.text


def test_missing_fields_return_usage_not_a_crash(commands: ChatCommands) -> None:
    for message in ("/remember", "/remember only-subject", "/recall", "/teach"):
        result = commands.handle(message)

        assert result is not None
        assert result.text.startswith("Usage:")


def test_reply_envelope_matches_the_brain_reply_shape(commands: ChatCommands) -> None:
    result = commands.handle("/help")

    assert result is not None

    reply = result.as_reply()

    assert reply["source"] == "command"
    assert reply["model_used"] is False
    assert reply["tool_calls"] == []
    assert reply["metadata"] == {"command": "/help"}
