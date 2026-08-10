"""Integration tests for core.kora.Kora.

These tests exercise the full Kora orchestrator with every dependency
injected as an isolated, temporary instance. No production database,
log file, or checkpoint is ever touched.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from brain.architecture import Kora as KoraModel
from brain.checkpoint_manager import CheckpointManager
from config.settings import CONTEXT_LENGTH, TOKENIZER_FILE, VOCAB_SIZE
from core.approval_queue import ApprovalQueue
from core.audit_log import AuditLog
from core.event_bus import EventBus
from core.kora import Kora
from core.mission_control import MissionControl
from knowledge.graph import KnowledgeGraph
from knowledge.manager import KnowledgeManager
from learning.engine import LearningEngine
from memory.database import MemoryDatabase
from memory.manager import MemoryManager


@pytest.fixture
def kora(tmp_path: Path) -> Kora:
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

    model = KoraModel(
        vocab_size=VOCAB_SIZE,
        context_length=CONTEXT_LENGTH,
        embedding_dim=32,
        num_heads=4,
        num_layers=2,
        dropout=0.0,
    )

    instance = Kora(
        audit_log=audit,
        memory=memory,
        knowledge=knowledge,
        learning=learning,
        events=EventBus(audit_log=audit),
        missions=MissionControl(audit_log=audit),
        approvals=ApprovalQueue(audit_log=audit),
        checkpoints=CheckpointManager(directory=tmp_path / "checkpoints"),
        tokenizer_file=TOKENIZER_FILE,
        model=model,
    )

    yield instance

    instance.shutdown()


def test_kora_starts_without_a_checkpoint(kora: Kora) -> None:
    status = kora.status()

    assert status["status"] == "online"
    assert status["checkpoint"] is None


def test_remember_and_recall_round_trip(kora: Kora) -> None:
    kora.remember(
        subject="Ella",
        content="Ella wants Kora to call her Ella.",
        memory_type="preference",
        importance=10,
    )

    results = kora.recall("Ella")

    assert len(results) == 1
    assert results[0]["subject"] == "Ella"


def test_learn_correction_is_reflected_in_status(kora: Kora) -> None:
    kora.learn_correction(
        situation="Ella asks for her name.",
        incorrect_response="I do not know.",
        corrected_response="Your name is Ella.",
        lesson="Remember Ella's name.",
    )

    assert kora.status()["corrections"] == 1


def test_knowledge_graph_round_trip(kora: Kora) -> None:
    kora.add_knowledge(name="Ella", entity_type="person")
    kora.add_knowledge(name="Project Kora", entity_type="project")

    kora.connect_knowledge(
        source_name="Ella",
        relationship_type="building",
        target_name="Project Kora",
        source_type="person",
        target_type="project",
    )

    relationships = kora.related_knowledge(entity_name="Ella")

    assert len(relationships) == 1
    assert relationships[0]["target_name"] == "Project Kora"

    status = kora.status()
    assert status["entities"] == 2
    assert status["relationships"] == 1


def test_mission_lifecycle_low_risk_executes_immediately(kora: Kora) -> None:
    kora.register_ability(
        "fake_module",
        lambda payload: {"success": True, "payload": payload},
    )

    kora.request_mission(
        name="Low risk test",
        module="fake_module",
        payload={"value": 1},
        risk="low",
        requires_approval=False,
    )

    results = kora.execute_queued()

    assert results == [{"success": True, "payload": {"value": 1}}]


def test_mission_lifecycle_high_risk_requires_approval(kora: Kora) -> None:
    kora.register_ability(
        "fake_module",
        lambda payload: {"success": True},
    )

    kora.request_mission(
        name="High risk test",
        module="fake_module",
        risk="high",
        requires_approval=True,
    )

    pending = kora.approvals.pending()
    assert len(pending) == 1

    # Nothing should execute until approved.
    assert kora.execute_queued() == []

    kora.approvals.approve(pending[0].mission_id, kora.missions)

    results = kora.execute_queued()
    assert results == [{"success": True}]


def test_chat_falls_back_to_direct_correction_when_available(kora: Kora) -> None:
    kora.learn_correction(
        situation="What is your name?",
        incorrect_response="Unknown.",
        corrected_response="I am Kora.",
        lesson="Always answer identity questions directly.",
    )

    response = kora.chat("What is your name?")

    assert response == "I am Kora."


def test_chat_hello_returns_greeting(kora: Kora) -> None:
    response = kora.chat("hello")

    assert "Ella" in response
    assert kora.last_chat_result is not None
    assert kora.last_chat_result.source.value == "intent_handler"


def test_chat_who_are_you_returns_identity(kora: Kora) -> None:
    response = kora.chat("who are you")

    assert "Kora" in response
    assert kora.last_chat_result.source.value == "knowledge"


def test_taught_correction_overrides_greeting_handler(kora: Kora) -> None:
    kora.learn_correction(
        situation="hello",
        incorrect_response="(not specified - taught via /teach)",
        corrected_response="Hi Ella. How are you today?",
        lesson="Use this response when the normalized trigger matches.",
    )

    response = kora.chat("hello")

    assert response == "Hi Ella. How are you today?"
    assert kora.last_chat_result.source.value == "correction"


def test_chat_what_do_you_remember_returns_stored_memories(kora: Kora) -> None:
    kora.remember(
        subject="Ella",
        content="Ella wants Kora to call her Ella.",
        importance=10,
    )

    response = kora.chat("what do you remember about me")

    assert "Ella wants Kora to call her Ella." in response
    assert kora.last_chat_result.source.value == "memory"


def test_chat_does_not_touch_production_databases(kora: Kora, tmp_path: Path) -> None:
    # The fixture wires every database/log path under tmp_path; simply
    # confirming the fixture-provided paths are used (and that chatting
    # succeeds without error) protects against accidental production
    # writes creeping back in.
    kora.chat("hello")

    assert kora.memory.database.database_path.is_relative_to(tmp_path)
    assert kora.knowledge.graph.database_path.is_relative_to(tmp_path)


def test_status_reports_expected_keys(kora: Kora) -> None:
    status = kora.status()

    expected_keys = {
        "status",
        "checkpoint",
        "vocabulary_size",
        "context_length",
        "memories",
        "corrections",
        "entities",
        "relationships",
        "pending_missions",
        "queued_missions",
    }

    assert expected_keys.issubset(status.keys())
