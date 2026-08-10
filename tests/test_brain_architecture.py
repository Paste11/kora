"""Unit tests for brain.architecture.Kora (the transformer model)."""

from __future__ import annotations

import pytest
import torch

from brain.architecture import Kora


VOCAB_SIZE = 64
CONTEXT_LENGTH = 16


def _build_model(**overrides: object) -> Kora:
    defaults: dict[str, object] = {
        "vocab_size": VOCAB_SIZE,
        "context_length": CONTEXT_LENGTH,
        "embedding_dim": 32,
        "num_heads": 4,
        "num_layers": 2,
        "dropout": 0.0,
    }
    defaults.update(overrides)
    return Kora(**defaults)  # type: ignore[arg-type]


def test_forward_returns_expected_output_shape() -> None:
    model = _build_model()
    model.eval()

    tokens = torch.tensor([[1, 2, 3, 4]], dtype=torch.long)

    with torch.no_grad():
        output = model(tokens)

    assert output.shape == (1, 4, VOCAB_SIZE)


def test_forward_rejects_non_2d_input() -> None:
    model = _build_model()

    tokens = torch.tensor([1, 2, 3], dtype=torch.long)

    with pytest.raises(ValueError):
        model(tokens)


def test_forward_rejects_sequence_longer_than_context_length() -> None:
    model = _build_model()

    tokens = torch.randint(
        low=0,
        high=VOCAB_SIZE,
        size=(1, CONTEXT_LENGTH + 1),
        dtype=torch.long,
    )

    with pytest.raises(ValueError):
        model(tokens)


def test_embedding_dim_must_be_divisible_by_num_heads() -> None:
    with pytest.raises(ValueError):
        _build_model(embedding_dim=30, num_heads=4)


def test_token_and_output_embeddings_are_tied() -> None:
    model = _build_model()

    assert model.output.weight is model.token_embedding.weight


def test_forward_is_deterministic_in_eval_mode_with_zero_dropout() -> None:
    model = _build_model()
    model.eval()

    tokens = torch.tensor([[1, 2, 3]], dtype=torch.long)

    with torch.no_grad():
        first_output = model(tokens)
        second_output = model(tokens)

    assert torch.equal(first_output, second_output)


def test_forward_supports_batches() -> None:
    model = _build_model()
    model.eval()

    tokens = torch.randint(
        low=0,
        high=VOCAB_SIZE,
        size=(3, CONTEXT_LENGTH),
        dtype=torch.long,
    )

    with torch.no_grad():
        output = model(tokens)

    assert output.shape == (3, CONTEXT_LENGTH, VOCAB_SIZE)
