"""Unit tests for training.trainer.

These exercise the pieces of the training loop that were pulled out
into standalone functions specifically so they could be tested without
running a full CLI training session: one training epoch, one
evaluation pass, building the (optional) validation loader, and
checkpoint saving with/without a validation loss.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import pytest
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

import training.dataset as dataset_module
import training.trainer as trainer_module
from brain.architecture import Kora
from training.trainer import (
    build_validation_loader,
    evaluate,
    next_checkpoint_version,
    run_training_epoch,
    save_checkpoint,
)

VOCAB_SIZE = 32
CONTEXT_LENGTH = 8


def _build_model() -> Kora:
    return Kora(
        vocab_size=VOCAB_SIZE,
        context_length=CONTEXT_LENGTH,
        embedding_dim=16,
        num_heads=2,
        num_layers=1,
        dropout=0.0,
    )


def _build_loader(num_windows: int = 6, batch_size: int = 2) -> DataLoader:
    inputs = torch.randint(
        low=0,
        high=VOCAB_SIZE,
        size=(num_windows, CONTEXT_LENGTH),
        dtype=torch.long,
    )
    targets = torch.randint(
        low=0,
        high=VOCAB_SIZE,
        size=(num_windows, CONTEXT_LENGTH),
        dtype=torch.long,
    )
    return DataLoader(
        TensorDataset(inputs, targets),
        batch_size=batch_size,
        shuffle=False,
    )


def test_run_training_epoch_returns_finite_average_loss_and_updates_weights() -> None:
    model = _build_model()
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.01)
    loss_function = nn.CrossEntropyLoss()
    loader = _build_loader()

    before = model.token_embedding.weight.detach().clone()

    average_loss = run_training_epoch(
        model=model,
        loader=loader,
        optimizer=optimizer,
        loss_function=loss_function,
        device=torch.device("cpu"),
    )

    after = model.token_embedding.weight.detach()

    assert average_loss == average_loss  # not NaN
    assert average_loss > 0.0
    assert not torch.equal(before, after)


def test_evaluate_does_not_update_weights() -> None:
    model = _build_model()
    loss_function = nn.CrossEntropyLoss()
    loader = _build_loader()

    before = model.token_embedding.weight.detach().clone()

    average_loss = evaluate(
        model=model,
        loader=loader,
        loss_function=loss_function,
        device=torch.device("cpu"),
    )

    after = model.token_embedding.weight.detach()

    assert average_loss > 0.0
    assert torch.equal(before, after)


def test_evaluate_leaves_no_grad_tracking_on_loss() -> None:
    model = _build_model()
    loss_function = nn.CrossEntropyLoss()
    loader = _build_loader()

    average_loss = evaluate(
        model=model,
        loader=loader,
        loss_function=loss_function,
        device=torch.device("cpu"),
    )

    assert isinstance(average_loss, float)


def test_build_validation_loader_returns_none_when_val_corpus_missing(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setitem(
        dataset_module._SPLIT_DATASET_FILES,
        "val",
        tmp_path / "does_not_exist.txt",
    )

    loader = build_validation_loader(context_length=8, batch_size=2)

    assert loader is None


def test_build_validation_loader_returns_loader_when_val_corpus_present(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    val_file = tmp_path / "val.txt"
    val_file.write_text(
        "Ella: Hello, Kora.\nKora: Hey Ella. " * 20,
        encoding="utf-8",
    )

    monkeypatch.setitem(
        dataset_module._SPLIT_DATASET_FILES,
        "val",
        val_file,
    )

    loader = build_validation_loader(context_length=8, batch_size=4)

    assert loader is not None
    assert len(loader.dataset) > 0


def test_save_checkpoint_omits_validation_metadata_when_val_loss_is_none(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        trainer_module,
        "CHECKPOINT_DIRECTORY",
        tmp_path,
    )

    model = _build_model()
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.01)

    save_checkpoint(
        model=model,
        optimizer=optimizer,
        epoch=1,
        loss=0.5,
        val_loss=None,
    )

    metadata = json.loads((tmp_path / "kora_0001.json").read_text(encoding="utf-8"))

    assert metadata["loss"] == 0.5
    assert "val_loss" not in metadata
    assert "val_perplexity" not in metadata


def test_save_checkpoint_includes_val_loss_and_perplexity_when_provided(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        trainer_module,
        "CHECKPOINT_DIRECTORY",
        tmp_path,
    )

    model = _build_model()
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.01)

    save_checkpoint(
        model=model,
        optimizer=optimizer,
        epoch=1,
        loss=0.5,
        val_loss=0.7,
    )

    metadata = json.loads((tmp_path / "kora_0001.json").read_text(encoding="utf-8"))

    assert metadata["val_loss"] == 0.7
    assert metadata["val_perplexity"] == math.exp(0.7)


def test_next_checkpoint_version_starts_at_one_in_empty_directory(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        trainer_module,
        "CHECKPOINT_DIRECTORY",
        tmp_path,
    )

    assert next_checkpoint_version() == 1
