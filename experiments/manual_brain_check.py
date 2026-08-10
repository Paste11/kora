"""A hand-run sanity check on the model's forward pass.

Moved here from ``model/test_brain.py``. It was never a test - it runs a
forward pass at import time and prints the result - but pytest collects
by filename, so it was picked up, failed to import (``from architecture
import Kora`` predates the move to ``brain/``), and aborted collection
of the entire suite for anyone who ran ``pytest <path>`` rather than
plain ``pytest``.

The real coverage for this lives in ``tests/test_brain_architecture.py``.
This is kept only because it is a convenient thing to run by hand.

    python -m experiments.manual_brain_check
"""

from __future__ import annotations

import torch

from brain.architecture import Kora

VOCAB_SIZE = 259
CONTEXT_LENGTH = 32


def main() -> None:
    model = Kora(vocab_size=VOCAB_SIZE, context_length=CONTEXT_LENGTH)
    tokens = torch.tensor([[10, 20, 30, 40]], dtype=torch.long)

    output = model(tokens)

    print(f"input  : {tuple(tokens.shape)}")
    print(f"output : {tuple(output.shape)}")
    print(f"logits : {output[0, -1, :10]}")


if __name__ == "__main__":
    main()
