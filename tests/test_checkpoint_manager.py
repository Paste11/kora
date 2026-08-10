"""Unit tests for brain.checkpoint_manager.CheckpointManager."""

from __future__ import annotations

from pathlib import Path

import pytest
import torch

from brain.checkpoint_manager import CheckpointManager


@pytest.fixture
def checkpoint_manager(tmp_path: Path) -> CheckpointManager:
    return CheckpointManager(directory=tmp_path)


def _tiny_model() -> torch.nn.Module:
    return torch.nn.Linear(in_features=2, out_features=2)


def test_list_checkpoints_empty_directory_returns_empty_list(
    checkpoint_manager: CheckpointManager,
) -> None:
    assert checkpoint_manager.list_checkpoints() == []


def test_latest_checkpoint_raises_when_none_exist(
    checkpoint_manager: CheckpointManager,
) -> None:
    with pytest.raises(FileNotFoundError):
        checkpoint_manager.latest_checkpoint()


def test_next_version_starts_at_one(checkpoint_manager: CheckpointManager) -> None:
    assert checkpoint_manager.next_version() == 1


def test_save_creates_checkpoint_and_metadata_files(
    checkpoint_manager: CheckpointManager,
) -> None:
    model = _tiny_model()

    checkpoint_path = checkpoint_manager.save(
        model=model,
        optimizer=None,
        metadata={"epoch": 1, "loss": 0.5},
    )

    assert checkpoint_path.exists()
    metadata_path = checkpoint_path.with_suffix(".json")
    assert metadata_path.exists()


def test_save_increments_version_across_multiple_saves(
    checkpoint_manager: CheckpointManager,
) -> None:
    model = _tiny_model()

    first_path = checkpoint_manager.save(model=model, optimizer=None, metadata={})
    second_path = checkpoint_manager.save(model=model, optimizer=None, metadata={})

    assert first_path.name == "kora_0001.pt"
    assert second_path.name == "kora_0002.pt"


def test_latest_checkpoint_returns_highest_version(
    checkpoint_manager: CheckpointManager,
) -> None:
    model = _tiny_model()

    checkpoint_manager.save(model=model, optimizer=None, metadata={})
    second_path = checkpoint_manager.save(model=model, optimizer=None, metadata={})

    assert checkpoint_manager.latest_checkpoint() == second_path


def test_load_model_state_round_trips_weights(
    checkpoint_manager: CheckpointManager,
) -> None:
    model = _tiny_model()
    original_weight = model.weight.detach().clone()

    checkpoint_manager.save(
        model=model,
        optimizer=None,
        metadata={"epoch": 3},
    )

    model_state, metadata = checkpoint_manager.load_model_state()

    assert torch.equal(model_state["weight"], original_weight)
    assert metadata["epoch"] == 3


def test_list_checkpoints_finds_checkpoints_in_nested_subdirectories(
    checkpoint_manager: CheckpointManager,
) -> None:
    legacy_directory = checkpoint_manager.directory / "legacy"
    legacy_directory.mkdir(parents=True, exist_ok=True)

    model = _tiny_model()
    torch.save(model.state_dict(), legacy_directory / "kora_0001.pt")

    checkpoints = checkpoint_manager.list_checkpoints()

    assert len(checkpoints) == 1
    assert checkpoints[0].name == "kora_0001.pt"
