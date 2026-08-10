"""What this machine can actually train, measured in hours rather than hope.

Scaling a model up is easy to *say*. The question that decides whether it
is worth starting is how long a given size would take to train properly
on the hardware actually sitting on the desk, and that question has a
measurable answer: training throughput in tokens per second.

This benchmark times real forward + backward + optimizer steps at several
model sizes and converts each into a wall-clock estimate. It uses random
token IDs deliberately - throughput is a property of the arithmetic, not
of what the tokens mean, so no corpus is needed to measure it.

    python -m training.benchmark_throughput

The "tokens needed" column uses the Chinchilla-optimal ratio of roughly
20 training tokens per parameter. That ratio is what "trained properly"
means; training far below it is what produced the current checkpoint,
which memorized 5,534 tokens and learned nothing generalizable.

Nothing here writes a checkpoint or touches the real corpus. It is a
measurement tool, safe to run and safe to interrupt.
"""

from __future__ import annotations

import argparse
import time
from dataclasses import dataclass

import torch

from brain.architecture import Kora

#: Training tokens per parameter for a compute-optimal run. The Chinchilla
#: result; the exact constant is debated but the order of magnitude is not,
#: and an order of magnitude is all this estimate needs to be useful.
TOKENS_PER_PARAMETER = 20

#: Steps timed after warmup. Small because the variance between steps is
#: low and the point is an order-of-magnitude answer, not a benchmark
#: suite - a long run would just heat the laptop up and slow itself down.
TIMED_STEPS = 8
WARMUP_STEPS = 3


@dataclass(frozen=True)
class SizeConfig:
    """One model size to time."""

    label: str
    vocab_size: int
    embedding_dim: int
    num_layers: int
    num_heads: int
    context_length: int
    batch_size: int


#: The current checkpoint, then a ladder toward "could this hold a chat".
#: Vocabulary jumps to 8k after the first row because 575 tokens is a
#: consequence of the tiny corpus, not a design choice worth scaling.
SIZES: tuple[SizeConfig, ...] = (
    SizeConfig("current (kora_0001)", 575, 128, 3, 4, 64, 16),
    SizeConfig("small", 8000, 256, 4, 4, 256, 8),
    SizeConfig("medium", 8000, 384, 6, 6, 256, 8),
    SizeConfig("large", 8000, 512, 8, 8, 256, 4),
    SizeConfig("xl (TinyStories-class)", 8000, 768, 12, 12, 256, 2),
)


def _humanize_hours(hours: float) -> str:
    """Hours, in whatever unit makes the number legible."""

    if hours < 1:
        return f"{hours * 60:.0f} min"

    if hours < 48:
        return f"{hours:.1f} hr"

    days = hours / 24

    if days < 365:
        return f"{days:.0f} days"

    return f"{days / 365:.1f} years"


def measure(config: SizeConfig) -> dict[str, float]:
    """Time real training steps at one size."""

    torch.manual_seed(0)

    model = Kora(
        vocab_size=config.vocab_size,
        context_length=config.context_length,
        embedding_dim=config.embedding_dim,
        num_heads=config.num_heads,
        num_layers=config.num_layers,
        dropout=0.0,
    )
    model.train()

    parameters = sum(p.numel() for p in model.parameters())
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4)
    loss_fn = torch.nn.CrossEntropyLoss()

    batch = torch.randint(
        0,
        config.vocab_size,
        (config.batch_size, config.context_length),
    )
    targets = torch.randint(
        0,
        config.vocab_size,
        (config.batch_size, config.context_length),
    )

    def step() -> None:
        optimizer.zero_grad(set_to_none=True)
        logits = model(batch)
        loss = loss_fn(
            logits.reshape(-1, config.vocab_size),
            targets.reshape(-1),
        )
        loss.backward()
        optimizer.step()

    for _ in range(WARMUP_STEPS):
        step()

    started = time.perf_counter()

    for _ in range(TIMED_STEPS):
        step()

    elapsed = time.perf_counter() - started

    tokens_per_step = config.batch_size * config.context_length
    tokens_per_second = (tokens_per_step * TIMED_STEPS) / elapsed

    tokens_needed = parameters * TOKENS_PER_PARAMETER
    hours = tokens_needed / tokens_per_second / 3600

    return {
        "parameters": parameters,
        "tokens_per_second": tokens_per_second,
        "tokens_needed": tokens_needed,
        "hours": hours,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--threads",
        type=int,
        default=None,
        help="Torch CPU threads. Defaults to whatever torch picks.",
    )
    arguments = parser.parse_args()

    if arguments.threads:
        torch.set_num_threads(arguments.threads)

    print(f"torch {torch.__version__} | CPU threads: {torch.get_num_threads()}")
    print(f"CUDA available: {torch.cuda.is_available()}")
    print()
    print(
        f"{'size':<24}{'params':>12}{'tok/sec':>10}"
        f"{'tokens needed':>16}{'time to train':>16}"
    )
    print("-" * 78)

    for config in SIZES:
        try:
            result = measure(config)
        except (RuntimeError, MemoryError) as error:
            print(f"{config.label:<24}{'out of memory':>54}  ({type(error).__name__})")
            continue

        print(
            f"{config.label:<24}"
            f"{result['parameters']:>12,.0f}"
            f"{result['tokens_per_second']:>10,.0f}"
            f"{result['tokens_needed']:>16,.0f}"
            f"{_humanize_hours(result['hours']):>16}"
        )

    print()
    print(
        "'time to train' is one compute-optimal pass at the measured rate, "
        "with nothing else running."
    )

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
