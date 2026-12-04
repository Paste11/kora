"""Kora must never answer Ella out of untrained weights without saying so.

The bug this file exists to keep fixed: ``core.kora`` built a model from
``config/settings.py``, poured whichever checkpoint was newest into it,
caught the resulting ``RuntimeError``, wrote a line to the audit log, and
carried on. The model in memory was randomly initialised. Every reply
after that was confident nonsense, and the status screen said "online".

Two properties are asserted here:

1. An architecture that disagrees with settings **loads anyway**, because
   the model is built to fit the checkpoint rather than the other way
   round. This is the common case after any retrain.
2. Whatever Kora had to work around is visible in ``status()`` and
   printed by ``print_status``. A degraded brain that looks identical to
   a healthy one is the failure mode, so silence is the thing being
   tested against.
"""

from __future__ import annotations

from pathlib import Path

import pytest
import torch

from brain.architecture import Kora as KoraModel
from brain.checkpoint_manager import CheckpointManager
from brain.model_spec import ModelSpec
from config.settings import TOKENIZER_FILE
from core.audit_log import AuditLog
from core.kora import Kora
from knowledge.graph import KnowledgeGraph
from knowledge.manager import KnowledgeManager
from learning.engine import LearningEngine
from memory.database import MemoryDatabase
from memory.manager import MemoryManager


def _build(tmp_path: Path, checkpoints: CheckpointManager) -> Kora:
    """A Kora with every store isolated, loading real checkpoints."""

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

    return Kora(
        audit_log=audit,
        memory=memory,
        knowledge=knowledge,
        learning=learning,
        checkpoints=checkpoints,
        tokenizer_file=TOKENIZER_FILE,
    )


@pytest.fixture
def checkpoints(tmp_path: Path) -> CheckpointManager:
    return CheckpointManager(directory=tmp_path / "checkpoints")


def _save(checkpoints: CheckpointManager, **architecture) -> KoraModel:
    # Defaults come from config/settings.py instead of being copied here.
    # The property under test is "a checkpoint matching the configured
    # architecture loads without warnings", and a hard-coded copy of the
    # numbers quietly stops testing that as soon as the config changes.
    configured = ModelSpec.from_settings()

    settings = {
        "vocab_size": configured.vocab_size,
        "context_length": configured.context_length,
        "embedding_dim": configured.embedding_dim,
        "num_heads": configured.num_heads,
        "num_layers": configured.num_layers,
    }
    settings.update(architecture)

    model = KoraModel(**settings, dropout=0.0)
    checkpoints.save(model=model, optimizer=None, metadata=dict(settings))

    return model


def test_a_matching_checkpoint_loads_with_no_warnings(tmp_path, checkpoints):
    saved = _save(checkpoints)

    kora = _build(tmp_path, checkpoints)

    try:
        assert kora.checkpoint_path is not None
        assert kora.status()["trained"] is True
        assert kora.model_warnings == []
        assert torch.equal(
            kora.model.token_embedding.weight, saved.token_embedding.weight
        )
    finally:
        kora.shutdown()


def test_an_architecture_mismatch_loads_the_checkpoints_shape(tmp_path, checkpoints):
    """The case that used to produce a randomly initialised model."""

    saved = _save(
        checkpoints, embedding_dim=64, num_layers=2, context_length=32, vocab_size=575
    )

    kora = _build(tmp_path, checkpoints)

    try:
        # It loaded, and it loaded the *real* weights.
        assert kora.checkpoint_path is not None
        assert torch.equal(
            kora.model.token_embedding.weight, saved.token_embedding.weight
        )

        # The model matches the checkpoint, not config/settings.py.
        assert kora.model.embedding_dim == 64
        assert kora.model.context_length == 32

        # And the drift is reported rather than hidden.
        assert any("different architecture" in w for w in kora.model_warnings)
        assert kora.status()["warnings"]
    finally:
        kora.shutdown()


def test_a_missing_head_count_is_reported(tmp_path, checkpoints):
    """num_heads cannot be recovered from shapes, so a guess must be flagged."""

    model = KoraModel(
        vocab_size=575, context_length=64, embedding_dim=128,
        num_heads=4, num_layers=3, dropout=0.0,
    )
    checkpoints.directory.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), checkpoints.directory / "kora_0001.pt")

    kora = _build(tmp_path, checkpoints)

    try:
        assert any("num_heads" in w for w in kora.model_warnings)
        assert kora.checkpoint_path is not None
    finally:
        kora.shutdown()


def test_no_checkpoint_at_all_is_stated_plainly(tmp_path, checkpoints):
    kora = _build(tmp_path, checkpoints)

    try:
        assert kora.checkpoint_path is None
        assert kora.status()["trained"] is False
        assert any("untrained" in w for w in kora.model_warnings)
    finally:
        kora.shutdown()


def test_unreadable_weights_degrade_loudly_rather_than_silently(tmp_path, checkpoints):
    """A file that is not a Kora model must not look like a working brain."""

    checkpoints.directory.mkdir(parents=True, exist_ok=True)
    torch.save(
        torch.nn.Linear(4, 4).state_dict(), checkpoints.directory / "kora_0001.pt"
    )

    kora = _build(tmp_path, checkpoints)

    try:
        assert kora.checkpoint_path is None
        assert kora.status()["trained"] is False
        assert any("could not be read" in w for w in kora.model_warnings)
    finally:
        kora.shutdown()


def test_status_reports_the_architecture_in_memory(tmp_path, checkpoints):
    """Reporting the configured architecture would be confidently wrong."""

    _save(checkpoints, embedding_dim=64, num_layers=2, context_length=32)

    kora = _build(tmp_path, checkpoints)

    try:
        status = kora.status()
        assert "dim 64" in status["architecture"]
        assert "2 layers" in status["architecture"]
        assert status["context_length"] == 32
    finally:
        kora.shutdown()


def test_print_status_surfaces_warnings(tmp_path, checkpoints, capsys):
    """A warning nobody sees is the same as no warning."""

    kora = _build(tmp_path, checkpoints)

    try:
        kora.print_status()
        printed = capsys.readouterr().out

        assert "untrained" in printed
    finally:
        kora.shutdown()


def test_the_newest_checkpoint_wins(tmp_path, checkpoints):
    _save(checkpoints, embedding_dim=128)
    newest = _save(checkpoints, embedding_dim=64)

    kora = _build(tmp_path, checkpoints)

    try:
        assert kora.checkpoint_path.name == "kora_0002.pt"
        assert torch.equal(
            kora.model.token_embedding.weight, newest.token_embedding.weight
        )
    finally:
        kora.shutdown()
