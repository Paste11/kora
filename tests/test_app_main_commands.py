"""Unit tests for app.main command handlers (/teach, /correct UX)."""

from __future__ import annotations

from pathlib import Path

import pytest

from app.main import handle_correction, handle_teach
from core.approval_queue import ApprovalQueue
from core.audit_log import AuditLog
from core.event_bus import EventBus
from core.kora import Kora
from core.mission_control import MissionControl
from brain.architecture import Kora as KoraModel
from brain.checkpoint_manager import CheckpointManager
from config.settings import CONTEXT_LENGTH, TOKENIZER_FILE, VOCAB_SIZE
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
        num_layers=1,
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


def test_teach_stores_correction_and_applies_immediately(
    kora: Kora, capsys: pytest.CaptureFixture[str]
) -> None:
    handle_teach(kora, "/teach hello | Hi Ella. How are you today?")

    captured = capsys.readouterr()
    assert "Got it" in captured.out

    response = kora.chat("hello")
    assert response == "Hi Ella. How are you today?"


def test_teach_rejects_wrong_field_count(
    kora: Kora, capsys: pytest.CaptureFixture[str]
) -> None:
    handle_teach(kora, "/teach hello")

    captured = capsys.readouterr()
    assert "Usage:" in captured.out
    assert "Received 1 field(s)" in captured.out


def test_correct_shows_field_count_and_example_on_error(
    kora: Kora, capsys: pytest.CaptureFixture[str]
) -> None:
    handle_correction(kora, "/correct only two | fields")

    captured = capsys.readouterr()
    assert "Usage:" in captured.out
    assert "Example:" in captured.out
    assert "Received 2 field(s), need 4." in captured.out


def test_correct_with_full_fields_succeeds(
    kora: Kora, capsys: pytest.CaptureFixture[str]
) -> None:
    handle_correction(
        kora,
        "/correct What is your name? | Unknown. | I am Kora. | "
        "Always answer identity questions directly.",
    )

    captured = capsys.readouterr()
    assert "Correction saved" in captured.out

    response = kora.chat("What is your name?")
    assert response == "I am Kora."
