from __future__ import annotations

import json
import re
from datetime import datetime
from pathlib import Path
from typing import TYPE_CHECKING, Any

import torch

from config.settings import CHECKPOINT_DIRECTORY

if TYPE_CHECKING:  # pragma: no cover - import only for type checking
    from brain.model_spec import ModelSpec


CHECKPOINT_PATTERN = re.compile(r"^kora_(\d{4})\.pt$")


class CheckpointManager:
    def __init__(self, directory: Path = CHECKPOINT_DIRECTORY):
        self.directory = Path(directory)
        self.directory.mkdir(parents=True, exist_ok=True)

    def list_checkpoints(self) -> list[Path]:
        checkpoints: list[tuple[int, Path]] = []

        for path in self.directory.rglob("kora_*.pt"):
            match = CHECKPOINT_PATTERN.match(path.name)

            if match:
                version = int(match.group(1))
                checkpoints.append((version, path))

        checkpoints.sort(key=lambda item: item[0])
        return [path for _, path in checkpoints]

    def latest_checkpoint(self) -> Path:
        checkpoints = self.list_checkpoints()

        if not checkpoints:
            raise FileNotFoundError(
                f"No Kora checkpoints were found in {self.directory}"
            )

        return checkpoints[-1]

    def next_version(self) -> int:
        checkpoints = self.list_checkpoints()

        if not checkpoints:
            return 1

        latest_match = CHECKPOINT_PATTERN.match(checkpoints[-1].name)

        if latest_match is None:
            raise RuntimeError("Unable to determine latest checkpoint version.")

        return int(latest_match.group(1)) + 1

    def save(
        self,
        model: torch.nn.Module,
        optimizer: torch.optim.Optimizer | None,
        metadata: dict[str, Any],
    ) -> Path:
        version = self.next_version()
        checkpoint_path = self.directory / f"kora_{version:04d}.pt"
        metadata_path = self.directory / f"kora_{version:04d}.json"

        package = {
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": (
                optimizer.state_dict() if optimizer is not None else None
            ),
            "metadata": metadata,
        }

        torch.save(package, checkpoint_path)

        saved_metadata = {
            **metadata,
            "version": version,
            "checkpoint": checkpoint_path.name,
            "created_at": datetime.now().isoformat(timespec="seconds"),
        }

        metadata_path.write_text(
            json.dumps(saved_metadata, indent=2),
            encoding="utf-8",
        )

        return checkpoint_path

    def load_model_state(
        self,
        checkpoint_path: Path | None = None,
    ) -> tuple[dict[str, torch.Tensor], dict[str, Any]]:
        selected_path = checkpoint_path or self.latest_checkpoint()

        package = torch.load(
            selected_path,
            map_location="cpu",
            weights_only=False,
        )

        # Supports both the original plain state_dict and newer packages.
        if "model_state_dict" in package:
            model_state = package["model_state_dict"]
            metadata = package.get("metadata", {})
        else:
            model_state = package
            metadata = {
                "legacy_checkpoint": True,
                "checkpoint": selected_path.name,
            }

        return model_state, metadata

    def inspect(
        self,
        checkpoint_path: Path | None = None,
    ) -> tuple["ModelSpec", dict[str, Any], dict[str, torch.Tensor]]:
        """Read a checkpoint's true architecture before building anything.

        Returns ``(spec, metadata, state)``. The spec is derived from the
        weights, so it describes what the checkpoint *is* rather than what
        its metadata claims - which is the difference between catching an
        architecture mismatch and shipping Ella a randomly initialised
        model that answers in confident nonsense.
        """

        from brain.model_spec import ModelSpec

        selected_path = checkpoint_path or self.latest_checkpoint()
        model_state, metadata = self.load_model_state(selected_path)
        spec = ModelSpec.from_state_dict(model_state, metadata)

        return spec, metadata, model_state