"""Pretraining Kora on bulk text, with a clock and a way out.

``training.trainer`` is built for the persona corpus: it loads one small
dataset, runs a fixed 60 epochs, and saves at the end. None of that fits
a 100M-token run on a laptop. Epochs are meaningless when a single pass
takes a day, "save at the end" loses everything to one crash, and the D:
drive on this machine disconnects intermittently.

So this trainer is step-based, time-bounded, and resumable:

- **Steps, not epochs.** Windows are sampled at random offsets from a
  memory-mapped token file, so there is no epoch to finish.
- **A wall clock.** ``--hours`` stops cleanly at a deadline. Set it to
  the length of a night out and it will be waiting, finished, in the
  morning.
- **Resume.** Every checkpoint carries its optimizer state and step
  count. Re-running picks up where it stopped, which matters on a
  machine whose storage drive drops.
- **Samples while it runs.** Loss curves say a model is improving. Only
  generated text says whether it is improving *toward anything*, which
  is the entire question being asked here.

Checkpoints go to ``checkpoints/pretrain/`` under their own names, so
``checkpoints/kora_0001.pt`` - the only working chat checkpoint - is
never touched or shadowed.

    python -m training.pretrain --hours 8
    python -m training.pretrain --hours 8 --resume
"""

from __future__ import annotations

import argparse
import json
import math
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

from brain.architecture import Kora
from config.settings import CHECKPOINT_DIRECTORY, DATASET_DIRECTORY, TOKENIZER_DIRECTORY

PRETRAIN_DIRECTORY = DATASET_DIRECTORY / "pretrain"
PRETRAIN_CHECKPOINTS = CHECKPOINT_DIRECTORY / "pretrain"
LOG_FILE = PRETRAIN_CHECKPOINTS / "pretrain_log.txt"

#: Prompts sampled at every checkpoint. Deliberately plain: the question
#: is whether the model produces English, not whether it is clever.
SAMPLE_PROMPTS: tuple[str, ...] = (
    "Once upon a time",
    "The computer was",
    "She said that",
)


@dataclass
class TrainConfig:
    """Everything that defines a run, saved alongside the weights."""

    embedding_dim: int = 256
    num_layers: int = 4
    num_heads: int = 4
    context_length: int = 256
    batch_size: int = 8
    learning_rate: float = 3e-4
    weight_decay: float = 0.01
    warmup_steps: int = 200
    grad_clip: float = 1.0
    dropout: float = 0.0


def _log(message: str) -> None:
    """Print, and append to the log the morning-after reader will open."""

    print(message, flush=True)
    LOG_FILE.parent.mkdir(parents=True, exist_ok=True)

    with LOG_FILE.open("a", encoding="utf-8") as handle:
        handle.write(message + "\n")


def load_meta() -> dict:
    meta_file = PRETRAIN_DIRECTORY / "meta.json"

    if not meta_file.exists():
        raise FileNotFoundError(
            f"No pretraining corpus at {PRETRAIN_DIRECTORY}.\n"
            "Run: python -m training.tokenize_corpus"
        )

    return json.loads(meta_file.read_text(encoding="utf-8"))


def sample_batch(
    tokens: np.memmap,
    batch_size: int,
    context_length: int,
    generator: np.random.Generator,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Draw random training windows straight out of the memory map.

    Random offsets rather than a shuffled index list: an index list over
    150M positions would itself cost more memory than the model.
    """

    highest = len(tokens) - context_length - 1
    offsets = generator.integers(0, highest, size=batch_size)

    inputs = np.stack(
        [tokens[offset: offset + context_length] for offset in offsets]
    ).astype(np.int64)

    targets = np.stack(
        [tokens[offset + 1: offset + context_length + 1] for offset in offsets]
    ).astype(np.int64)

    return torch.from_numpy(inputs), torch.from_numpy(targets)


@torch.no_grad()
def estimate_loss(
    model: Kora,
    tokens: np.memmap,
    config: TrainConfig,
    loss_fn: nn.Module,
    batches: int,
    generator: np.random.Generator,
) -> float:
    """Average loss over a few random batches of held-out tokens."""

    model.eval()
    total = 0.0

    for _ in range(batches):
        inputs, targets = sample_batch(
            tokens, config.batch_size, config.context_length, generator
        )
        logits = model(inputs)
        total += loss_fn(
            logits.reshape(-1, model.vocab_size), targets.reshape(-1)
        ).item()

    model.train()

    return total / max(1, batches)


@torch.no_grad()
def generate(
    model: Kora,
    tokenizer,
    prompt: str,
    max_new_tokens: int = 48,
    temperature: float = 0.8,
    top_k: int = 40,
) -> str:
    """Sample a continuation, so progress can be read rather than inferred."""

    model.eval()
    ids = tokenizer.encode(prompt).ids or [0]
    tokens = torch.tensor([ids], dtype=torch.long)

    for _ in range(max_new_tokens):
        window = tokens[:, -model.context_length:]
        logits = model(window)[:, -1, :] / max(temperature, 1e-5)

        if top_k:
            values, _ = torch.topk(logits, min(top_k, logits.size(-1)))
            logits[logits < values[:, [-1]]] = -float("inf")

        probabilities = torch.softmax(logits, dim=-1)
        nxt = torch.multinomial(probabilities, num_samples=1)
        tokens = torch.cat([tokens, nxt], dim=1)

    model.train()

    return tokenizer.decode(tokens[0].tolist())


def learning_rate_at(step: int, total: int, config: TrainConfig) -> float:
    """Linear warmup, then cosine decay to a tenth of the peak."""

    if step < config.warmup_steps:
        return config.learning_rate * (step + 1) / config.warmup_steps

    progress = (step - config.warmup_steps) / max(1, total - config.warmup_steps)
    progress = min(1.0, max(0.0, progress))

    return config.learning_rate * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * progress)))


def latest_checkpoint() -> Path | None:
    if not PRETRAIN_CHECKPOINTS.exists():
        return None

    checkpoints = sorted(PRETRAIN_CHECKPOINTS.glob("pretrain_*.pt"))

    return checkpoints[-1] if checkpoints else None


def save(
    model: Kora,
    optimizer: torch.optim.Optimizer,
    config: TrainConfig,
    step: int,
    train_loss: float,
    val_loss: float,
    vocab_size: int,
    tokenizer_name: str,
) -> Path:
    PRETRAIN_CHECKPOINTS.mkdir(parents=True, exist_ok=True)
    path = PRETRAIN_CHECKPOINTS / f"pretrain_{step:07d}.pt"

    torch.save(
        {
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "metadata": {
                "step": step,
                "train_loss": train_loss,
                "val_loss": val_loss,
                "val_perplexity": math.exp(min(val_loss, 20)),
                "vocab_size": vocab_size,
                "tokenizer": tokenizer_name,
                "config": asdict(config),
            },
        },
        path,
    )

    # Keep the three most recent. A 5M-param checkpoint is ~60 MB with
    # optimizer state, and an overnight run would otherwise quietly fill
    # a drive that other things depend on.
    checkpoints = sorted(PRETRAIN_CHECKPOINTS.glob("pretrain_*.pt"))

    for stale in checkpoints[:-3]:
        stale.unlink(missing_ok=True)

    return path


def main() -> int:
    parser = argparse.ArgumentParser(description="Pretrain Kora on bulk text.")
    parser.add_argument("--hours", type=float, default=8.0)
    parser.add_argument("--max-steps", type=int, default=1_000_000)
    parser.add_argument("--eval-every", type=int, default=500)
    parser.add_argument("--embedding-dim", type=int, default=256)
    parser.add_argument("--layers", type=int, default=4)
    parser.add_argument("--heads", type=int, default=4)
    parser.add_argument("--context", type=int, default=256)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--resume", action="store_true")
    arguments = parser.parse_args()

    torch.manual_seed(42)
    generator = np.random.default_rng(42)

    meta = load_meta()
    vocab_size = int(meta["vocab_size"])

    config = TrainConfig(
        embedding_dim=arguments.embedding_dim,
        num_layers=arguments.layers,
        num_heads=arguments.heads,
        context_length=arguments.context,
        batch_size=arguments.batch_size,
    )

    train_tokens = np.memmap(
        PRETRAIN_DIRECTORY / "train.bin", dtype=np.uint16, mode="r"
    )
    val_tokens = np.memmap(PRETRAIN_DIRECTORY / "val.bin", dtype=np.uint16, mode="r")

    model = Kora(
        vocab_size=vocab_size,
        context_length=config.context_length,
        embedding_dim=config.embedding_dim,
        num_heads=config.num_heads,
        num_layers=config.num_layers,
        dropout=config.dropout,
    )

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=config.learning_rate,
        weight_decay=config.weight_decay,
        betas=(0.9, 0.95),
    )
    loss_fn = nn.CrossEntropyLoss()

    start_step = 0

    if arguments.resume:
        checkpoint_path = latest_checkpoint()

        if checkpoint_path:
            payload = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
            model.load_state_dict(payload["model_state_dict"])
            optimizer.load_state_dict(payload["optimizer_state_dict"])
            start_step = int(payload["metadata"]["step"])
            _log(f"Resumed from {checkpoint_path.name} at step {start_step:,}")

    from tokenizers import Tokenizer

    tokenizer = Tokenizer.from_file(str(TOKENIZER_DIRECTORY / meta["tokenizer"]))
    parameters = sum(p.numel() for p in model.parameters())
    deadline = time.time() + arguments.hours * 3600

    _log("=" * 66)
    _log(f"KORA PRETRAINING  |  started {time.strftime('%Y-%m-%d %H:%M:%S')}")
    _log("=" * 66)
    _log(f"parameters   : {parameters:,}")
    _log(f"vocab        : {vocab_size:,}  ({meta['tokenizer']})")
    _log(f"train tokens : {len(train_tokens):,}")
    _log(f"val tokens   : {len(val_tokens):,}")
    _log(f"context      : {config.context_length}  batch: {config.batch_size}")
    _log(f"budget       : {arguments.hours:.1f} hours")
    _log("=" * 66)

    model.train()
    step = start_step
    running = 0.0
    counted = 0
    started = time.time()
    stop_reason = "max steps reached"

    try:
        while step < arguments.max_steps:
            if time.time() >= deadline:
                stop_reason = "time budget reached"
                break

            learning_rate = learning_rate_at(step, arguments.max_steps, config)

            for group in optimizer.param_groups:
                group["lr"] = learning_rate

            inputs, targets = sample_batch(
                train_tokens, config.batch_size, config.context_length, generator
            )

            optimizer.zero_grad(set_to_none=True)
            logits = model(inputs)
            loss = loss_fn(logits.reshape(-1, vocab_size), targets.reshape(-1))
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), config.grad_clip)
            optimizer.step()

            running += loss.item()
            counted += 1
            step += 1

            if step % arguments.eval_every == 0:
                train_loss = running / max(1, counted)
                running, counted = 0.0, 0

                val_loss = estimate_loss(
                    model, val_tokens, config, loss_fn, 20, generator
                )

                elapsed = time.time() - started
                tokens_seen = (step - start_step) * config.batch_size * config.context_length
                remaining = max(0.0, deadline - time.time())

                _log(
                    f"step {step:>7,} | train {train_loss:.4f} | val {val_loss:.4f} "
                    f"| ppl {math.exp(min(val_loss, 20)):>8,.1f} "
                    f"| {tokens_seen / max(elapsed, 1):,.0f} tok/s "
                    f"| {remaining / 3600:.1f}h left"
                )

                path = save(
                    model, optimizer, config, step, train_loss, val_loss,
                    vocab_size, meta["tokenizer"],
                )

                if step % (arguments.eval_every * 4) == 0:
                    _log("  --- samples " + "-" * 50)

                    for prompt in SAMPLE_PROMPTS:
                        text = generate(model, tokenizer, prompt).replace("\n", " ")
                        _log(f"  {prompt!r} -> {text[:220]}")

                    _log(f"  --- saved {path.name} " + "-" * 40)

    except KeyboardInterrupt:
        stop_reason = "interrupted"

    val_loss = estimate_loss(model, val_tokens, config, loss_fn, 20, generator)
    path = save(
        model, optimizer, config, step,
        running / max(1, counted) if counted else float("nan"),
        val_loss, vocab_size, meta["tokenizer"],
    )

    _log("")
    _log("=" * 66)
    _log(f"STOPPED: {stop_reason} at step {step:,}")
    _log(f"final val loss {val_loss:.4f}  (perplexity {math.exp(min(val_loss, 20)):,.1f})")
    _log(f"checkpoint: {path}")
    _log("=" * 66)
    _log("")
    _log("Final samples:")

    for prompt in SAMPLE_PROMPTS:
        _log(f"  {prompt!r} -> {generate(model, tokenizer, prompt)[:300]}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
