"""The whole assistant, end to end, on throwaway stores.

Every other test here covers one subsystem. This one answers the
different question: does the thing a person actually runs still work?
Startup, a conversation, memory that survives a restart, a correction
that changes behaviour, hostile input, clean shutdown.

It exists because unit tests kept passing while the runtime was broken -
the checkpoint loader could hand back a randomly initialised model and
every module-level test stayed green, because each module was fine. Only
running it end to end shows that.

Isolated by construction. An earlier version of this ran against the
real Kora and wrote 'SmokeEntity' into Ella's knowledge graph, two test
memories into her database, and a fake correction into her training
corpus. A smoke test that pollutes what it is testing is worse than none,
so every store here is a tmp_path.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from brain.architecture import Kora as KoraModel
from brain.checkpoint_manager import CheckpointManager
from brain.model_spec import ModelSpec
from config.settings import TOKENIZER_FILE, VOCAB_SIZE
from core.audit_log import AuditLog
from core.kora import Kora
from knowledge.graph import KnowledgeGraph
from knowledge.manager import KnowledgeManager
from learning.engine import LearningEngine
from memory.database import MemoryDatabase
from memory.manager import MemoryManager


def _kora(tmp_path: Path) -> Kora:
    """A complete Kora whose every store lives under tmp_path."""

    audit = AuditLog(log_directory=tmp_path / "logs")

    checkpoints = CheckpointManager(directory=tmp_path / "checkpoints")

    # Built from config/settings.py so the checkpoint matches the
    # configured architecture: a warning-free startup is the property
    # under test here, not one particular set of numbers.
    configured = ModelSpec.from_settings()

    checkpoints.save(
        model=configured.build(dropout=0.0),
        optimizer=None,
        metadata={
            "vocab_size": configured.vocab_size,
            "context_length": configured.context_length,
            "embedding_dim": configured.embedding_dim,
            "num_heads": configured.num_heads,
            "num_layers": configured.num_layers,
        },
    )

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

    return Kora(
        audit_log=audit,
        memory=memory,
        knowledge=knowledge,
        learning=learning,
        checkpoints=checkpoints,
        tokenizer_file=TOKENIZER_FILE,
    )


@pytest.fixture
def kora(tmp_path: Path):
    instance = _kora(tmp_path)
    yield instance
    instance.shutdown()


def test_startup_reports_a_loaded_brain(kora):
    status = kora.status()

    assert status["status"] == "online"
    assert status["trained"] is True
    assert status["warnings"] == []
    assert f"vocab {VOCAB_SIZE}" in status["architecture"]


def test_a_conversation_is_answered_without_the_model(kora):
    """Deterministic-first: the social turns never reach generation."""

    for message in ("hello", "good morning", "thanks", "bye"):
        reply = kora.chat(message)

        assert reply.strip()
        assert kora.last_chat_result.source.value in {
            "correction", "intent_handler", "knowledge", "memory",
        }
        assert not kora.last_chat_result.model_used


def test_every_reply_is_clean_text(kora):
    """Whatever the model does, what reaches Ella must be printable."""

    reply = kora.chat("tell me about an obscure topic with no stored answer")

    assert isinstance(reply, str)
    assert reply.strip()
    assert all(ord(c) >= 32 or c in "\n\t" for c in reply)
    assert len(reply) < 4000


def test_memory_round_trips(kora):
    kora.remember(subject="cable", content="The storage drive cable is loose.")

    hits = kora.recall("cable", limit=5)

    assert any("cable" in hit["content"].lower() for hit in hits)


def test_a_correction_changes_the_next_answer(kora):
    question = "what colour is the drive light"

    kora.learn_correction(
        situation=question,
        incorrect_response="I do not know",
        corrected_response="Blue when idle.",
        lesson="Answer drive-light questions with blue.",
    )

    assert kora.chat(question) == "Blue when idle."
    assert kora.last_chat_result.source.value == "correction"


def test_knowledge_links_without_duplicating_entities(kora):
    kora.add_knowledge(name="Widget", entity_type="component", description="a part")
    kora.connect_knowledge(
        source_name="Widget", relationship_type="used_by", target_name="Ella"
    )

    widgets = [
        entity
        for entity in kora.search_knowledge("Widget", limit=10)
        if entity["name"] == "Widget"
    ]

    assert len(widgets) == 1
    assert widgets[0]["entity_type"] == "component"


@pytest.mark.parametrize(
    "hostile",
    ["   ", "\x00\x01\x02", "?" * 500, "🙂" * 40, "/notacommand", "'; DROP TABLE memories;--"],
)
def test_hostile_input_does_not_crash_the_runtime(kora, hostile):
    reply = kora.chat(hostile)

    assert isinstance(reply, str)


def test_memory_and_corrections_survive_a_restart(tmp_path):
    """Persistence is the difference between an assistant and a demo."""

    first = _kora(tmp_path)
    first.remember(subject="cable", content="The storage drive cable is loose.")
    first.learn_correction(
        situation="restart check",
        incorrect_response="no",
        corrected_response="Still here.",
        lesson="Persist across restarts.",
    )
    first.shutdown()

    second = _kora(tmp_path)

    try:
        assert any(
            "cable" in hit["content"].lower()
            for hit in second.recall("cable", limit=5)
        )
        assert second.chat("restart check") == "Still here."
        assert second.status()["trained"] is True
    finally:
        second.shutdown()


def test_shutdown_is_idempotent_enough_to_be_safe(tmp_path):
    """The CLI calls shutdown in a finally block, including after errors."""

    instance = _kora(tmp_path)
    instance.shutdown()

    # A second call must not raise; the finally block can run twice on
    # an interrupted start.
    try:
        instance.shutdown()
    except Exception as error:  # pragma: no cover - failure is the assert
        pytest.fail(f"second shutdown raised {type(error).__name__}: {error}")
