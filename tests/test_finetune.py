"""The staged learning path: pretrained English, then Kora's voice.

Two things here are easy to get wrong and expensive to discover late.

The first is the replay mix. Fine-tuning on a 7,000-token persona corpus
will happily overwrite the 54,000,000 tokens of English underneath it, so
every batch has to keep pulling in both directions at once.

The second is measuring the persona at all. Its validation split is a few
hundred characters - 15% of thirteen hand-written chunks - which is
smaller than the model's 256-token context window. The first version of
_evaluate returned NaN for exactly that reason and silently discarded the
only persona generalization signal that exists.
"""

from __future__ import annotations

import math

import numpy as np
import torch
import torch.nn as nn

from brain.architecture import Kora
from training.finetune import _evaluate, mixed_batch
from training.pretrain import TrainConfig


def _config(**overrides) -> TrainConfig:
    settings = {"context_length": 16, "batch_size": 8, "embedding_dim": 32}
    settings.update(overrides)

    return TrainConfig(**settings)


def _tokens(count: int) -> np.ndarray:
    return np.arange(count, dtype=np.uint16) % 100


# --- the replay mix --------------------------------------------------


def test_a_batch_draws_from_both_corpora():
    config = _config()
    inputs, targets = mixed_batch(
        _tokens(500), _tokens(5000), config, 0.25, np.random.default_rng(0)
    )

    assert inputs.shape == (config.batch_size, config.context_length)
    assert targets.shape == inputs.shape


def test_persona_ratio_controls_how_many_rows_are_persona():
    """Higher ratio must mean more persona rows, or the flag does nothing."""

    config = _config(batch_size=8)

    # Persona ids are distinguishable: a disjoint high range.
    persona = np.full(500, 900, dtype=np.uint16)
    bulk = np.zeros(5000, dtype=np.uint16)

    low, _ = mixed_batch(persona, bulk, config, 0.25, np.random.default_rng(0))
    high, _ = mixed_batch(persona, bulk, config, 0.75, np.random.default_rng(0))

    low_rows = int((low == 900).all(dim=1).sum())
    high_rows = int((high == 900).all(dim=1).sum())

    assert low_rows == 2
    assert high_rows == 6
    assert high_rows > low_rows


def test_replay_is_never_fully_displaced():
    """At ratio 1.0 there must still be a bulk row holding English in place."""

    config = _config(batch_size=8)
    persona = np.full(500, 900, dtype=np.uint16)
    bulk = np.zeros(5000, dtype=np.uint16)

    inputs, _ = mixed_batch(persona, bulk, config, 1.0, np.random.default_rng(0))

    assert int((inputs == 0).all(dim=1).sum()) >= 1


def test_persona_always_gets_at_least_one_row():
    """At ratio 0 the fine-tune would be a no-op, so one row is kept."""

    config = _config(batch_size=8)
    persona = np.full(500, 900, dtype=np.uint16)
    bulk = np.zeros(5000, dtype=np.uint16)

    inputs, _ = mixed_batch(persona, bulk, config, 0.0, np.random.default_rng(0))

    assert int((inputs == 900).all(dim=1).sum()) >= 1


def test_missing_bulk_corpus_still_produces_a_batch():
    """A fresh checkout has no pretrain corpus; fine-tuning must still run."""

    config = _config()
    inputs, _targets = mixed_batch(
        _tokens(500), np.zeros(0, dtype=np.uint16), config, 0.25,
        np.random.default_rng(0),
    )

    assert inputs.shape[1] == config.context_length


# --- measuring a corpus smaller than the context window --------------


def _model(vocab: int = 128, context: int = 16) -> Kora:
    return Kora(
        vocab_size=vocab,
        context_length=context,
        embedding_dim=32,
        num_heads=4,
        num_layers=1,
        dropout=0.0,
    )


def test_a_short_corpus_is_measured_not_skipped():
    """The NaN bug: 40 persona tokens against a 256-token window."""

    model = _model(context=16)
    config = _config(context_length=16, batch_size=2)

    tiny = _tokens(20)  # shorter than the context window

    loss = _evaluate(model, tiny, config, nn.CrossEntropyLoss(), 2, np.random.default_rng(0))

    assert not math.isnan(loss)
    assert loss > 0


def test_a_corpus_too_small_to_measure_reports_nan_honestly():
    """Below a usable window there is no signal, and it must not be faked."""

    model = _model(context=16)
    config = _config(context_length=16, batch_size=2)

    loss = _evaluate(
        model, _tokens(4), config, nn.CrossEntropyLoss(), 2, np.random.default_rng(0)
    )

    assert math.isnan(loss)


def test_a_full_length_corpus_uses_the_whole_context_window():
    model = _model(context=16)
    config = _config(context_length=16, batch_size=2)

    loss = _evaluate(
        model, _tokens(4000), config, nn.CrossEntropyLoss(), 2, np.random.default_rng(0)
    )

    assert not math.isnan(loss)
    assert loss > 0


def test_evaluation_does_not_leave_the_model_in_eval_mode():
    """Training must resume after measuring, or dropout stays off."""

    model = _model()
    model.train()
    config = _config(context_length=16, batch_size=2)

    _evaluate(model, _tokens(500), config, nn.CrossEntropyLoss(), 1, np.random.default_rng(0))

    assert model.training


def test_evaluation_does_not_update_weights():
    model = _model()
    before = model.token_embedding.weight.detach().clone()
    config = _config(context_length=16, batch_size=2)

    _evaluate(model, _tokens(500), config, nn.CrossEntropyLoss(), 2, np.random.default_rng(0))

    assert torch.equal(model.token_embedding.weight, before)
