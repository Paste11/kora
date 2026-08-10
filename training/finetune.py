"""Turning the pretrained model into Kora.

``training.pretrain`` produced a model that writes English. It does not
know who it is: prompted with "Once upon a time" it writes a children's
story, because that is what it read. Kora's persona lives in a separate
5,534-token corpus of hand-written dialogue - far too small to train a
language model on, and exactly the right size to *steer* one that already
has language.

That is the staged architecture this file completes:

    bulk corpus  -> training.pretrain  -> knows English
    persona      -> training.finetune  -> knows it is Kora
    corrections  -> build_corpus       -> feeds the next finetune

The third line is what makes ``/correct`` more than a lookup table.
``training.build_corpus`` already folds corrections and memories into the
persona corpus, so every correction Ella teaches becomes training signal
the next time this runs. Until now nothing consumed that corpus at a size
worth training, so the loop was open at this end.

Catastrophic forgetting
-----------------------
Fine-tuning a model on 5,000 tokens will happily destroy the 54,000,000
it already learned from. The defence here is replay: each batch is mostly
bulk text with a minority of persona, so the model is still being asked
to model English while it learns a voice. ``--persona-ratio`` controls
the mix, and the default of 0.25 is deliberately conservative - it is far
easier to run this again for longer than to recover a model that has
forgotten how to write.

    python -m training.finetune
    python -m training.finetune --steps 3000 --persona-ratio 0.35
"""

from __future__ import annotations

import argparse
import math
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

from brain.checkpoint_manager import CheckpointManager
from brain.model_spec import ModelSpec
from config.settings import (
    COMPILED_DATASET_FILE,
    COMPILED_VALIDATION_DATASET_FILE,
    DATASET_DIRECTORY,
    TOKENIZER_DIRECTORY,
)
from training.build_corpus import build_corpus
from training.pretrain import (
    PRETRAIN_CHECKPOINTS,
    PRETRAIN_DIRECTORY,
    latest_checkpoint,
    learning_rate_at,
    sample_batch,
    TrainConfig,
)

#: Prompts sampled during the run. These are the ones that should change
#: as the persona takes hold - a model that still answers "Who are you?"
#: with a fairy tale has not finished.
SAMPLE_PROMPTS: tuple[str, ...] = (
    "Ella: Who are you?\nKora:",
    "Ella: Good morning.\nKora:",
    "Ella: Can you spend money?\nKora:",
)


def _encode(path: Path, tokenizer) -> np.ndarray:
    """Tokenize a text file into a flat uint16 array."""

    if not path.exists():
        return np.zeros(0, dtype=np.uint16)

    text = path.read_text(encoding="utf-8")

    if not text.strip():
        return np.zeros(0, dtype=np.uint16)

    return np.asarray(tokenizer.encode(text).ids, dtype=np.uint16)


def mixed_batch(
    persona: np.ndarray,
    bulk: np.ndarray,
    config: TrainConfig,
    persona_ratio: float,
    generator: np.random.Generator,
) -> tuple[torch.Tensor, torch.Tensor]:
    """One batch drawn from both corpora.

    Splitting within the batch rather than alternating whole batches
    keeps every optimizer step pulled in both directions at once, which
    is what stops the persona rows from walking the model away from
    English between replay steps.
    """

    persona_rows = int(round(config.batch_size * persona_ratio))
    persona_rows = max(1, min(config.batch_size - 1, persona_rows))
    bulk_rows = config.batch_size - persona_rows

    parts: list[tuple[torch.Tensor, torch.Tensor]] = []

    if bulk_rows > 0 and len(bulk) > config.context_length + 1:
        parts.append(sample_batch(bulk, bulk_rows, config.context_length, generator))

    persona_config_rows = (
        persona_rows if len(persona) > config.context_length + 1 else 0
    )

    if persona_config_rows:
        parts.append(
            sample_batch(persona, persona_config_rows, config.context_length, generator)
        )

    if not parts:
        raise ValueError(
            "Neither corpus is long enough for the configured context length."
        )

    inputs = torch.cat([part[0] for part in parts], dim=0)
    targets = torch.cat([part[1] for part in parts], dim=0)

    return inputs, targets


@torch.no_grad()
def _evaluate(model, tokens, config, loss_fn, batches, generator) -> float:
    """Average loss over random windows, adapting to a short corpus.

    The persona validation split is tiny - a few hundred characters,
    because 15% of thirteen hand-written chunks is two chunks. Measuring
    it at the model's full 256-token context needs 257 tokens it does not
    have, and the first version of this returned NaN and silently gave up
    the only persona generalization signal there is.

    A shorter window is still a valid measurement: the model reads
    positions 0..n and predicts the next token exactly as it would mid
    sequence. So the window shrinks to fit rather than refusing.
    """

    usable = len(tokens) - 2

    if usable < 8:
        return float("nan")

    window = min(config.context_length, usable)

    model.eval()
    total = 0.0

    for _ in range(batches):
        inputs, targets = sample_batch(tokens, config.batch_size, window, generator)
        logits = model(inputs)
        total += loss_fn(
            logits.reshape(-1, model.vocab_size), targets.reshape(-1)
        ).item()

    model.train()

    return total / max(1, batches)


@torch.no_grad()
def _sample(model, tokenizer, prompt: str, max_new_tokens: int = 40) -> str:
    model.eval()
    ids = tokenizer.encode(prompt).ids or [0]
    tokens = torch.tensor([ids], dtype=torch.long)

    for _ in range(max_new_tokens):
        window = tokens[:, -model.context_length:]
        logits = model(window)[:, -1, :] / 0.8
        values, _ = torch.topk(logits, min(40, logits.size(-1)))
        logits[logits < values[:, [-1]]] = -float("inf")
        nxt = torch.multinomial(torch.softmax(logits, dim=-1), num_samples=1)
        tokens = torch.cat([tokens, nxt], dim=1)

    model.train()
    text = tokenizer.decode(tokens[0, len(ids):].tolist())

    return text.split("\nElla:")[0].strip()


def main() -> int:
    parser = argparse.ArgumentParser(description="Fine-tune the pretrained model.")
    parser.add_argument("--steps", type=int, default=1500)
    parser.add_argument("--persona-ratio", type=float, default=0.25)
    parser.add_argument("--learning-rate", type=float, default=3e-5)
    parser.add_argument("--eval-every", type=int, default=250)
    parser.add_argument(
        "--from-checkpoint",
        type=Path,
        default=None,
        help="Defaults to the newest checkpoint in checkpoints/pretrain/.",
    )
    parser.add_argument(
        "--no-save",
        action="store_true",
        help=(
            "Run without writing a checkpoint. Use for smoke tests: a saved "
            "run becomes the newest kora_NNNN.pt and Kora would load it."
        ),
    )
    arguments = parser.parse_args()

    torch.manual_seed(42)
    generator = np.random.default_rng(42)

    source = arguments.from_checkpoint or latest_checkpoint()

    if source is None or not Path(source).exists():
        print(
            f"No pretrained checkpoint found in {PRETRAIN_CHECKPOINTS}.\n"
            "Run: python -m training.pretrain --hours 6"
        )
        return 1

    payload = torch.load(source, map_location="cpu", weights_only=False)
    state = payload["model_state_dict"]
    metadata = payload.get("metadata", {})
    spec = ModelSpec.from_state_dict(state, metadata)

    print(f"Starting from : {Path(source).name}")
    print(f"Architecture  : {spec.describe()}")

    if spec.heads_were_inferred:
        print("  ! head count was not recorded; guessed. See brain/model_spec.py")

    tokenizer_name = spec.tokenizer_name or "kora_bpe_8192.json"
    tokenizer_path = TOKENIZER_DIRECTORY / tokenizer_name

    if not tokenizer_path.exists():
        print(f"Tokenizer {tokenizer_name} is missing from {TOKENIZER_DIRECTORY}.")
        return 1

    from tokenizers import Tokenizer

    tokenizer = Tokenizer.from_file(str(tokenizer_path))

    # Rebuild the persona corpus first so any corrections taught since the
    # last run are included. This is the join between /correct and training.
    print("Building persona corpus (includes corrections and memories)...")
    build_corpus()

    persona_train = _encode(COMPILED_DATASET_FILE, tokenizer)
    persona_val = _encode(COMPILED_VALIDATION_DATASET_FILE, tokenizer)

    bulk_path = PRETRAIN_DIRECTORY / "train.bin"
    bulk = (
        np.memmap(bulk_path, dtype=np.uint16, mode="r")
        if bulk_path.exists()
        else np.zeros(0, dtype=np.uint16)
    )

    config = TrainConfig(
        embedding_dim=spec.embedding_dim,
        num_layers=spec.num_layers,
        num_heads=spec.num_heads,
        context_length=spec.context_length,
        batch_size=8,
        learning_rate=arguments.learning_rate,
        warmup_steps=min(100, max(10, arguments.steps // 10)),
    )

    model = spec.build(dropout=0.05)
    model.load_state_dict(state)
    model.train()

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=config.learning_rate,
        weight_decay=config.weight_decay,
        betas=(0.9, 0.95),
    )
    loss_fn = nn.CrossEntropyLoss()

    print(f"persona tokens: {len(persona_train):,} (val {len(persona_val):,})")
    print(f"bulk tokens   : {len(bulk):,}")
    print(f"mix           : {arguments.persona_ratio:.0%} persona per batch")
    print(f"steps         : {arguments.steps} at lr {config.learning_rate}")
    print("-" * 66)

    if len(persona_train) <= config.context_length + 1:
        print(
            "The persona corpus is smaller than one context window. "
            "Add material to datasets/raw or teach corrections first."
        )
        return 1

    started = time.time()
    running = 0.0
    counted = 0

    for step in range(1, arguments.steps + 1):
        learning_rate = learning_rate_at(step, arguments.steps, config)

        for group in optimizer.param_groups:
            group["lr"] = learning_rate

        inputs, targets = mixed_batch(
            persona_train, bulk, config, arguments.persona_ratio, generator
        )

        optimizer.zero_grad(set_to_none=True)
        logits = model(inputs)
        loss = loss_fn(logits.reshape(-1, spec.vocab_size), targets.reshape(-1))
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), config.grad_clip)
        optimizer.step()

        running += loss.item()
        counted += 1

        if step % arguments.eval_every == 0 or step == arguments.steps:
            persona_loss = _evaluate(
                model, persona_val, config, loss_fn, 10, generator
            )
            bulk_loss = _evaluate(model, bulk, config, loss_fn, 10, generator)

            print(
                f"step {step:>6,} | train {running / max(1, counted):.4f} "
                f"| persona {persona_loss:.4f} | bulk {bulk_loss:.4f} "
                f"| {time.time() - started:.0f}s"
            )
            running, counted = 0.0, 0

    print("-" * 66)
    print("Samples after fine-tuning:\n")

    for prompt in SAMPLE_PROMPTS:
        shown = prompt.replace("\n", " ")
        print(f"  {shown}")
        print(f"    -> {_sample(model, tokenizer, prompt)[:220]}\n")

    persona_loss = _evaluate(model, persona_val, config, loss_fn, 20, generator)
    bulk_loss = _evaluate(model, bulk, config, loss_fn, 20, generator)

    if arguments.no_save:
        print("--no-save: nothing written.")
        return 0

    # Saved through CheckpointManager so it lands as kora_NNNN.pt and
    # core.kora picks it up as the newest checkpoint automatically. The
    # metadata is what lets it do that safely: architecture *and*
    # tokenizer, so the model is never paired with the wrong vocabulary.
    manager = CheckpointManager()
    path = manager.save(
        model=model,
        optimizer=optimizer,
        metadata={
            "stage": "finetune",
            "base_checkpoint": Path(source).name,
            "steps": arguments.steps,
            "persona_ratio": arguments.persona_ratio,
            "loss": persona_loss,
            "persona_val_loss": persona_loss,
            "bulk_val_loss": bulk_loss,
            "persona_perplexity": math.exp(min(persona_loss, 20)),
            "vocab_size": spec.vocab_size,
            "context_length": spec.context_length,
            "embedding_dim": spec.embedding_dim,
            "num_heads": spec.num_heads,
            "num_layers": spec.num_layers,
            "tokenizer": tokenizer_name,
        },
    )

    print(f"Saved {path.name}")
    print("Kora will load it on next start. Check with: python -m app.main")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
