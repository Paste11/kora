from __future__ import annotations

import json
import math
import time
from datetime import datetime

import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from brain.architecture import Kora
from config.settings import (
    BATCH_SIZE,
    CHECKPOINT_DIRECTORY,
    CONTEXT_LENGTH,
    DROPOUT,
    EMBEDDING_DIM,
    EPOCHS,
    LEARNING_RATE,
    NUM_HEADS,
    NUM_LAYERS,
    VOCAB_SIZE,
    WEIGHT_DECAY,
)
from training.dataset import KoraTextDataset


def next_checkpoint_version() -> int:
    CHECKPOINT_DIRECTORY.mkdir(
        parents=True,
        exist_ok=True,
    )

    versions: list[int] = []

    for path in CHECKPOINT_DIRECTORY.glob(
        "kora_*.pt"
    ):
        try:
            versions.append(
                int(path.stem.split("_")[1])
            )
        except (
            IndexError,
            ValueError,
        ):
            continue

    return max(versions, default=0) + 1


def run_training_epoch(
    model: Kora,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    loss_function: nn.Module,
    device: torch.device,
) -> float:
    """Run one training epoch and return the average training loss.

    Pulled out of ``main`` so it can be exercised directly in tests
    without going through the full CLI training loop.
    """

    model.train()
    total_loss = 0.0

    for inputs, targets in loader:
        inputs = inputs.to(device)
        targets = targets.to(device)

        optimizer.zero_grad(set_to_none=True)

        logits = model(inputs)

        loss = loss_function(
            logits.reshape(-1, model.vocab_size),
            targets.reshape(-1),
        )

        loss.backward()

        torch.nn.utils.clip_grad_norm_(
            model.parameters(),
            max_norm=1.0,
        )

        optimizer.step()

        total_loss += loss.item()

    return total_loss / len(loader)


@torch.no_grad()
def evaluate(
    model: Kora,
    loader: DataLoader,
    loss_function: nn.Module,
    device: torch.device,
) -> float:
    """Compute average loss over ``loader`` with no gradient updates.

    This is the held-out generalization signal training loss alone
    cannot provide: training loss can (and, on a tiny repeated corpus,
    does) fall purely from memorization. The caller is responsible for
    restoring ``model.train()`` afterward if more training follows;
    this function only reads ``model.eval()`` state, it does not mutate
    training progress.
    """

    model.eval()
    total_loss = 0.0

    for inputs, targets in loader:
        inputs = inputs.to(device)
        targets = targets.to(device)

        logits = model(inputs)

        loss = loss_function(
            logits.reshape(-1, model.vocab_size),
            targets.reshape(-1),
        )

        total_loss += loss.item()

    return total_loss / len(loader)


def build_validation_loader(
    context_length: int = CONTEXT_LENGTH,
    batch_size: int = BATCH_SIZE,
) -> DataLoader | None:
    """Build the held-out validation loader, or ``None`` if unavailable.

    A missing/too-small validation corpus is a normal state (a fresh
    checkout, or a bootstrap corpus too small to hold any chunks out)
    rather than an error: training still works without it, it just has
    no generalization signal until ``python -m training.build_corpus``
    has produced a usable ``val`` split.
    """

    try:
        dataset = KoraTextDataset(
            context_length=context_length,
            split="val",
        )
    except (FileNotFoundError, ValueError) as error:
        print(
            "No validation corpus available "
            f"({error}). Training will proceed without held-out "
            "evaluation. Run `python -m training.build_corpus` to "
            "produce one."
        )
        return None

    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        drop_last=False,
    )


def save_checkpoint(
    model: Kora,
    optimizer: torch.optim.Optimizer,
    epoch: int,
    loss: float,
    val_loss: float | None = None,
) -> None:
    version = next_checkpoint_version()

    checkpoint_path = (
        CHECKPOINT_DIRECTORY
        / f"kora_{version:04d}.pt"
    )

    metadata_path = (
        CHECKPOINT_DIRECTORY
        / f"kora_{version:04d}.json"
    )

    metadata: dict[str, object] = {
        "version": version,
        "epoch": epoch,
        "loss": loss,
        "vocab_size": VOCAB_SIZE,
        "context_length": CONTEXT_LENGTH,
        "embedding_dim": EMBEDDING_DIM,
        "num_heads": NUM_HEADS,
        "num_layers": NUM_LAYERS,
        "created_at": datetime.now().isoformat(
            timespec="seconds"
        ),
    }

    # Additive-only: older checkpoints (and any code reading them) never
    # had this key and do not need it, so it is omitted rather than
    # written as null when no validation split was available.
    if val_loss is not None:
        metadata["val_loss"] = val_loss
        metadata["val_perplexity"] = math.exp(val_loss)

    package = {
        "model_state_dict": (
            model.state_dict()
        ),
        "optimizer_state_dict": (
            optimizer.state_dict()
        ),
        "metadata": metadata,
    }

    torch.save(
        package,
        checkpoint_path,
    )

    metadata_path.write_text(
        json.dumps(
            metadata,
            indent=2,
        ),
        encoding="utf-8",
    )

    print(
        f"\nCheckpoint saved: {checkpoint_path}"
    )


def main() -> None:
    torch.manual_seed(42)

    device = torch.device("cpu")

    dataset = KoraTextDataset(
        context_length=CONTEXT_LENGTH
    )

    loader = DataLoader(
        dataset,
        batch_size=BATCH_SIZE,
        shuffle=True,
        drop_last=False,
    )

    validation_loader = build_validation_loader(
        context_length=CONTEXT_LENGTH,
        batch_size=BATCH_SIZE,
    )

    model = Kora(
        vocab_size=VOCAB_SIZE,
        context_length=CONTEXT_LENGTH,
        embedding_dim=EMBEDDING_DIM,
        num_heads=NUM_HEADS,
        num_layers=NUM_LAYERS,
        dropout=DROPOUT,
    ).to(device)

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=LEARNING_RATE,
        weight_decay=WEIGHT_DECAY,
    )

    loss_function = nn.CrossEntropyLoss()

    scheduler = (
        torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer,
            T_max=max(EPOCHS, 1),
        )
    )

    parameter_count = sum(
        parameter.numel()
        for parameter in model.parameters()
    )

    print("=" * 55)
    print("KORA TRAINING")
    print("=" * 55)
    print(f"Device: {device}")
    print(f"Parameters: {parameter_count:,}")
    print(f"Vocabulary: {VOCAB_SIZE}")
    print(f"Dataset windows: {len(dataset):,}")
    print(
        f"Validation windows: "
        f"{len(validation_loader.dataset):,}"
        if validation_loader is not None
        else "Validation windows: none (no validation split available)"
    )
    print(f"Epochs: {EPOCHS}")
    print("=" * 55)

    best_loss = math.inf
    best_val_loss: float | None = None
    average_loss = math.inf
    val_loss: float | None = None
    started_at = time.time()

    try:
        for epoch in range(1, EPOCHS + 1):
            average_loss = run_training_epoch(
                model=model,
                loader=loader,
                optimizer=optimizer,
                loss_function=loss_function,
                device=device,
            )

            scheduler.step()

            if average_loss < best_loss:
                best_loss = average_loss

            status_line = (
                f"Epoch {epoch:03d}/{EPOCHS} | "
                f"Train loss {average_loss:.4f} | "
                f"LR {scheduler.get_last_lr()[0]:.6f}"
            )

            if validation_loader is not None:
                val_loss = evaluate(
                    model=model,
                    loader=validation_loader,
                    loss_function=loss_function,
                    device=device,
                )

                if best_val_loss is None or val_loss < best_val_loss:
                    best_val_loss = val_loss

                status_line += f" | Val loss {val_loss:.4f}"

            print(status_line)

        elapsed = time.time() - started_at

        print(
            f"\nTraining finished in "
            f"{elapsed / 60:.1f} minutes."
        )

        save_checkpoint(
            model=model,
            optimizer=optimizer,
            epoch=EPOCHS,
            loss=best_loss,
            val_loss=best_val_loss,
        )

    except KeyboardInterrupt:
        print(
            "\nTraining interrupted. "
            "Saving current state."
        )

        save_checkpoint(
            model=model,
            optimizer=optimizer,
            epoch=epoch,
            loss=average_loss,
            val_loss=val_loss,
        )


if __name__ == "__main__":
    main()
