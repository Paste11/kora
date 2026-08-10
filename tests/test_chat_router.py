"""Unit tests for brain.chat_router.ChatRouter."""

from __future__ import annotations

from pathlib import Path

import pytest

from brain.chat_router import ChatRouter, Source
from brain.intent_classifier import Intent
from core.audit_log import AuditLog
from knowledge.graph import KnowledgeGraph
from knowledge.manager import KnowledgeManager
from learning.engine import LearningEngine
from memory.database import MemoryDatabase
from memory.manager import MemoryManager
from personality.profile import Personality


class _StubChatEngine:
    """A minimal stand-in for ChatEngine that never touches torch."""

    def __init__(self, canned_response: str = "This is a model response.") -> None:
        self.canned_response = canned_response
        self.history: list[tuple[str, str]] = []
        self.calls: list[str] = []

    def generate_raw(self, user_message: str) -> str:
        self.calls.append(user_message)
        return self.canned_response


@pytest.fixture
def router_dependencies(tmp_path: Path):
    audit = AuditLog(log_directory=tmp_path / "logs")

    memory = MemoryManager(
        database=MemoryDatabase(database_path=tmp_path / "memory.db"),
        audit_log=audit,
    )

    knowledge = KnowledgeManager(
        graph=KnowledgeGraph(database_path=tmp_path / "knowledge.db"),
        audit_log=audit,
    )

    learning = LearningEngine(
        memory=memory,
        knowledge=knowledge,
        audit_log=audit,
        dataset_directory=tmp_path / "corrections",
    )

    personality = Personality(user_name="Ella")

    return memory, knowledge, learning, personality


def _make_router(deps, chat_engine=None) -> ChatRouter:
    memory, knowledge, learning, personality = deps

    return ChatRouter(
        chat_engine=chat_engine or _StubChatEngine(),
        memory=memory,
        knowledge=knowledge,
        learning=learning,
        personality=personality,
    )


def test_greeting_routes_to_intent_handler_not_model(router_dependencies) -> None:
    engine = _StubChatEngine()
    router = _make_router(router_dependencies, chat_engine=engine)

    result = router.route("hello")

    assert result.source == Source.INTENT_HANDLER
    assert result.intent == Intent.GREETING
    assert "Ella" in result.response
    assert engine.calls == []


def test_identity_uses_knowledge_source(router_dependencies) -> None:
    router = _make_router(router_dependencies)

    result = router.route("who are you")

    assert result.source == Source.KNOWLEDGE
    assert result.intent == Intent.IDENTITY


def test_memory_query_routes_to_memory_and_reports_ids(router_dependencies) -> None:
    memory, _, _, _ = router_dependencies
    memory.remember(subject="Ella", content="Ella loves cats.", importance=9)

    router = _make_router(router_dependencies)

    result = router.route("what do you remember about me")

    assert result.source == Source.MEMORY
    assert "Ella loves cats." in result.response
    assert len(result.memory_ids_used) == 1


def test_thanks_and_farewell_route_correctly(router_dependencies) -> None:
    router = _make_router(router_dependencies)

    thanks_result = router.route("thanks")
    farewell_result = router.route("bye")

    assert thanks_result.intent == Intent.THANKS
    assert farewell_result.intent == Intent.FAREWELL


def test_correction_overrides_greeting_handler(router_dependencies) -> None:
    _, _, learning, _ = router_dependencies
    learning.learn_correction(
        situation="hello",
        incorrect_response="(not specified - taught via /teach)",
        corrected_response="Hi Ella. How are you today?",
        lesson="Use this response when the normalized trigger matches.",
    )

    engine = _StubChatEngine()
    router = _make_router(router_dependencies, chat_engine=engine)

    result = router.route("hello")

    assert result.source == Source.CORRECTION
    assert result.response == "Hi Ella. How are you today?"
    assert result.correction_used is True
    assert engine.calls == []


def test_unrelated_message_falls_back_to_model(router_dependencies) -> None:
    engine = _StubChatEngine(canned_response="A general chat reply about llamas.")
    router = _make_router(router_dependencies, chat_engine=engine)

    result = router.route("tell me something about llamas")

    assert result.source == Source.MODEL_FALLBACK
    assert result.model_used is True
    assert engine.calls == ["tell me something about llamas"]


def test_model_unusable_output_becomes_safe_fallback(router_dependencies) -> None:
    from config.settings import SAFE_FALLBACK_MESSAGE

    engine = _StubChatEngine(canned_response=SAFE_FALLBACK_MESSAGE)
    router = _make_router(router_dependencies, chat_engine=engine)

    result = router.route("tell me something obscure")

    assert result.source == Source.SAFE_FALLBACK
    assert result.model_used is False


def test_slash_command_is_not_treated_as_chat(router_dependencies) -> None:
    router = _make_router(router_dependencies)

    result = router.route("/status")

    assert result.source == Source.SAFE_FALLBACK
    assert result.metadata.get("reason") == "unhandled_command_passthrough"
