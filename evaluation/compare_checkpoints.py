"""Put two checkpoints side by side before trusting one over the other.

Kora loads the newest checkpoint at startup, so finishing a training run
silently changes which brain answers Ella. That is convenient and it is
also how a regression ships: the new model is newer, not necessarily
better, and nothing about the filename says which.

Comparing across tokenizers
---------------------------
The obvious metric is the wrong one. Perplexity is per *token*, and
these models do not share a vocabulary - ``kora_0001`` has 575 tokens,
the pretrained line has 8,192. A model whose tokenizer packs more
characters into each token gets a worse-looking perplexity for free,
having done nothing wrong. Comparing those numbers directly is
meaningless, and it would flatter whichever model tokenizes finely.

So this reports **bits per character**, which is tokenizer-independent:

    bits/char = (loss_in_nats x tokens) / (ln 2 x characters)

Same text, same units, honest comparison. Lower is better.

    python -m evaluation.compare_checkpoints
    python -m evaluation.compare_checkpoints checkpoints/kora_0001.pt checkpoints/kora_0002.pt
"""

from __future__ import annotations

import argparse
import math
import sys
from dataclasses import dataclass
from pathlib import Path

import torch
import torch.nn as nn

from brain.checkpoint_manager import CheckpointManager
from brain.model_spec import ModelSpec
from config.settings import (
    COMPILED_DATASET_FILE,
    COMPILED_VALIDATION_DATASET_FILE,
    TOKENIZER_DIRECTORY,
    TOKENIZER_FILE,
)

#: Fixed prompts, fixed seed, so two runs differ only by the model.
PROMPTS: tuple[str, ...] = (
    "Ella: Who are you?\nKora:",
    "Ella: Good morning.\nKora:",
    "Ella: Can you spend money?\nKora:",
    "Ella: What is Project Kora?\nKora:",
    "Ella: Are you a gremlin?\nKora:",
)


@dataclass
class Report:
    name: str
    spec: ModelSpec
    tokenizer_name: str
    #: Scored on the corpus the models were trained on. kora_0001 reached
    #: a training loss of 0.031 on this text, which means it memorized it,
    #: so this column measures recall and not much else.
    seen_bits: float
    #: Scored on text held out of training. This is the column that says
    #: whether a model learned anything transferable.
    unseen_bits: float
    samples: list[str]


def _load(path: Path):
    """Build a model matching this checkpoint and pair it with its tokenizer."""

    from tokenizers import Tokenizer

    payload = torch.load(path, map_location="cpu", weights_only=False)
    state = payload.get("model_state_dict", payload)
    metadata = payload.get("metadata", {}) if isinstance(payload, dict) else {}

    spec = ModelSpec.from_state_dict(state, metadata)
    model = spec.build(dropout=0.0)
    model.load_state_dict(state)
    model.eval()

    tokenizer_file = (
        TOKENIZER_DIRECTORY / spec.tokenizer_name
        if spec.tokenizer_name and (TOKENIZER_DIRECTORY / spec.tokenizer_name).exists()
        else TOKENIZER_FILE
    )

    return model, Tokenizer.from_file(str(tokenizer_file)), spec, tokenizer_file.name


@torch.no_grad()
def bits_per_character(model, tokenizer, text: str) -> float:
    """Average bits the model needs per character of ``text``.

    Tokenizer-independent, so it is valid to compare between models that
    do not share a vocabulary.
    """

    ids = tokenizer.encode(text).ids

    if len(ids) < 2 or not text:
        return float("nan")

    loss_fn = nn.CrossEntropyLoss(reduction="sum")
    window = model.context_length
    total_nats = 0.0
    counted = 0

    # Non-overlapping windows: every token is predicted exactly once, so
    # the total is a true sum over the text rather than a weighted average
    # of overlapping contexts.
    for start in range(0, len(ids) - 1, window):
        chunk = ids[start : start + window + 1]

        if len(chunk) < 2:
            break

        inputs = torch.tensor([chunk[:-1]], dtype=torch.long)
        targets = torch.tensor([chunk[1:]], dtype=torch.long)

        logits = model(inputs)
        total_nats += loss_fn(
            logits.reshape(-1, model.vocab_size), targets.reshape(-1)
        ).item()
        counted += targets.numel()

    if not counted:
        return float("nan")

    return total_nats / (math.log(2) * len(text))


@torch.no_grad()
def generate(model, tokenizer, prompt: str, max_new_tokens: int = 40) -> str:
    ids = tokenizer.encode(prompt).ids or [0]
    tokens = torch.tensor([ids], dtype=torch.long)

    for _ in range(max_new_tokens):
        logits = model(tokens[:, -model.context_length:])[:, -1, :] / 0.8
        values, _ = torch.topk(logits, min(40, logits.size(-1)))
        logits[logits < values[:, [-1]]] = -float("inf")
        nxt = torch.multinomial(torch.softmax(logits, dim=-1), num_samples=1)
        tokens = torch.cat([tokens, nxt], dim=1)

    text = tokenizer.decode(tokens[0, len(ids):].tolist())

    for stop in ("\nElla:", "\nKora:", "Ella:"):
        text = text.split(stop)[0]

    return " ".join(text.split())


def evaluate(path: Path, seen: str, unseen: str) -> Report:
    torch.manual_seed(1234)

    model, tokenizer, spec, tokenizer_name = _load(path)

    return Report(
        name=path.name,
        spec=spec,
        tokenizer_name=tokenizer_name,
        seen_bits=bits_per_character(model, tokenizer, seen),
        unseen_bits=bits_per_character(model, tokenizer, unseen),
        samples=[generate(model, tokenizer, prompt) for prompt in PROMPTS],
    )


def main() -> int:
    parser = argparse.ArgumentParser(description="Compare two checkpoints.")
    parser.add_argument("checkpoints", nargs="*", type=Path)
    arguments = parser.parse_args()

    paths = list(arguments.checkpoints)

    if not paths:
        manager = CheckpointManager()
        found = manager.list_checkpoints()

        if len(found) < 2:
            print(
                "Need two checkpoints to compare; "
                f"found {len(found)} in {manager.directory}."
            )
            return 1

        paths = [found[0], found[-1]]

    missing = [path for path in paths if not path.exists()]

    if missing:
        print(f"Not found: {', '.join(str(path) for path in missing)}")
        return 1

    if not COMPILED_DATASET_FILE.exists():
        print(
            f"No persona corpus at {COMPILED_DATASET_FILE}. "
            "Run: python -m training.build_corpus"
        )
        return 1

    seen = COMPILED_DATASET_FILE.read_text(encoding="utf-8")
    unseen = (
        COMPILED_VALIDATION_DATASET_FILE.read_text(encoding="utf-8")
        if COMPILED_VALIDATION_DATASET_FILE.exists()
        else ""
    )

    reports = [evaluate(path, seen, unseen) for path in paths]

    print("=" * 74)
    print("CHECKPOINT COMPARISON")
    print("=" * 74)
    print("bits/char is tokenizer-independent, so it is valid across models")
    print("that do not share a vocabulary. Lower is better.\n")
    print(f"  seen   : {len(seen):,} chars of the persona corpus (trained on)")
    print(f"  unseen : {len(unseen):,} chars held out of training\n")

    print(f"{'checkpoint':<22}{'architecture':<34}{'seen':>9}{'unseen':>9}")
    print("-" * 74)

    for report in reports:
        unseen_text = (
            f"{report.unseen_bits:>9.3f}"
            if not math.isnan(report.unseen_bits)
            else f"{'n/a':>9}"
        )
        print(
            f"{report.name:<22}{report.spec.describe():<34}"
            f"{report.seen_bits:>9.3f}{unseen_text}"
        )

    print()
    print(
        "Read 'seen' with suspicion. kora_0001 reached a training loss of\n"
        "0.031 on that corpus, which is memorization - it will win that\n"
        "column by reciting, and winning it proves nothing. 'unseen' is\n"
        "the column that says whether a model learned anything."
    )

    usable = [r for r in reports if not math.isnan(r.unseen_bits)]

    if len(usable) == len(reports) and len(usable) > 1:
        best = min(usable, key=lambda item: item.unseen_bits)
        print(f"\nBetter on held-out text: {best.name}")

    for index, prompt in enumerate(PROMPTS):
        print("\n" + "=" * 74)
        print(prompt.replace("\n", " "))
        print("-" * 74)

        for report in reports:
            print(f"  [{report.name}]")
            print(f"    {report.samples[index][:300] or '(empty)'}")

    print("\n" + "=" * 74)
    print(
        "Numbers rank compression, not usefulness. Read the samples: the "
        "model is\nKora's last-resort fallback, so what matters is whether "
        "its output is\nsomething Ella would rather see than the safe "
        "fallback message."
    )

    return 0


if __name__ == "__main__":
    sys.exit(main())
