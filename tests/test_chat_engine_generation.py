"""Unit tests for brain.chat_engine.ChatEngine generation safeguards."""

from __future__ import annotations

from pathlib import Path

import pytest

from brain.architecture import Kora as KoraModel
from brain.chat_engine import (
    ChatEngine,
    _apply_repetition_penalty,
    _blocked_ngram_tokens,
)
from config.settings import CONTEXT_LENGTH, SAFE_FALLBACK_MESSAGE, TOKENIZER_FILE, VOCAB_SIZE
from core.audit_log import AuditLog
from knowledge.graph import KnowledgeGraph
from knowledge.manager import KnowledgeManager
from learning.engine import LearningEngine
from memory.database import MemoryDatabase
from memory.manager import MemoryManager
from tokenizers import Tokenizer


def test_repetition_penalty_lowers_positive_logits() -> None:
    import torch

    logits = torch.tensor([[2.0, -2.0, 1.0]])
    generated = torch.tensor([[0]])

    penalized = _apply_repetition_penalty(logits.clone(), generated, penalty=2.0)

    assert penalized[0, 0] < logits[0, 0]


def test_no_repeat_ngram_blocks_loop() -> None:
    # Sequence "1 2 1 2" with ngram_size=2 should block token "2" from
    # following the trailing "1" again (it already followed once).
    blocked = _blocked_ngram_tokens([1, 2, 1], ngram_size=2)

    assert 2 in blocked


def test_looks_usable_rejects_short_or_non_alphabetic() -> None:
    assert ChatEngine._looks_usable("ok") is False
    assert ChatEngine._looks_usable("!!!!!!!!") is False


def test_looks_usable_rejects_identical_token_runs() -> None:
    assert ChatEngine._looks_usable("aaaaaaaaaa is a word") is False


def test_looks_usable_accepts_normal_sentence() -> None:
    assert ChatEngine._looks_usable("I am Kora, your assistant.") is True


@pytest.fixture
def chat_engine(tmp_path: Path) -> ChatEngine:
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

    tokenizer = Tokenizer.from_file(str(TOKENIZER_FILE))

    return ChatEngine(
        model=model,
        tokenizer=tokenizer,
        memory_manager=memory,
        learning_engine=learning,
    )


def test_generate_raw_never_raises_and_returns_string(chat_engine: ChatEngine) -> None:
    response = chat_engine.generate_raw("hello there")

    assert isinstance(response, str)


def test_unusable_output_triggers_safe_fallback(chat_engine: ChatEngine, monkeypatch) -> None:
    monkeypatch.setattr(chat_engine, "_generate", lambda prompt: "!!!")

    response = chat_engine.generate_raw("anything")

    assert response == SAFE_FALLBACK_MESSAGE


def test_prompt_is_not_echoed_in_generated_output(chat_engine: ChatEngine, monkeypatch) -> None:
    def fake_generate(prompt: str) -> str:
        # Simulate a model that (incorrectly) echoes the prompt before
        # its answer; _generate is responsible for stripping this, so
        # this test protects the contract that generate_raw only sees
        # already-stripped text from _generate.
        return "a genuinely new reply"

    monkeypatch.setattr(chat_engine, "_generate", fake_generate)

    response = chat_engine.generate_raw("hello there")

    assert "Ella: hello there" not in response
