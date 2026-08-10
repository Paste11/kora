"""A checkpoint must be able to describe itself.

The failure being prevented: Kora built a model from config/settings.py,
poured a mismatched checkpoint into it, swallowed the exception, and
answered Ella out of randomly initialised weights. Nothing on screen
distinguished that from a working assistant.
"""

from __future__ import annotations

import pytest
import torch

from brain.architecture import Kora
from brain.checkpoint_manager import CheckpointManager
from brain.model_spec import IncompatibleCheckpoint, ModelSpec


def _model(**overrides) -> Kora:
    settings = {
        "vocab_size": 120,
        "context_length": 32,
        "embedding_dim": 64,
        "num_heads": 4,
        "num_layers": 2,
    }
    settings.update(overrides)

    return Kora(**settings)


# --- reading architecture out of weights -----------------------------


def test_spec_is_read_from_tensor_shapes():
    model = _model()

    spec = ModelSpec.from_state_dict(model.state_dict(), {"num_heads": 4})

    assert spec.vocab_size == 120
    assert spec.context_length == 32
    assert spec.embedding_dim == 64
    assert spec.num_layers == 2
    assert spec.num_heads == 4
    assert not spec.heads_were_inferred


def test_layer_count_comes_from_the_weights_not_metadata():
    """Metadata can lie or be missing; the tensors cannot."""

    model = _model(num_layers=5)

    spec = ModelSpec.from_state_dict(model.state_dict(), {"num_layers": 99})

    assert spec.num_layers == 5


def test_missing_metadata_still_yields_a_usable_spec():
    """Legacy checkpoints are a bare state_dict with no metadata at all."""

    model = _model()

    spec = ModelSpec.from_state_dict(model.state_dict())

    assert spec.vocab_size == 120
    assert spec.embedding_dim == 64
    assert spec.heads_were_inferred


def test_inferred_head_count_always_divides_the_embedding_dimension():
    """An indivisible head count makes the model impossible to build."""

    model = _model(embedding_dim=64)

    spec = ModelSpec.from_state_dict(model.state_dict())

    assert spec.embedding_dim % spec.num_heads == 0
    spec.build()  # must not raise


def test_a_bad_metadata_head_count_is_rejected_not_trusted():
    """6 heads does not divide 64, so it cannot be what this was trained with."""

    model = _model(embedding_dim=64)

    spec = ModelSpec.from_state_dict(model.state_dict(), {"num_heads": 6})

    assert spec.num_heads != 6
    assert spec.heads_were_inferred


def test_head_count_is_flagged_because_it_cannot_be_verified():
    """The one parameter that can be wrong without failing loudly.

    Attention packs its projections as 3*d x d no matter how many heads
    split d, so a 4-head checkpoint loads cleanly into an 8-head model
    and then computes something else. There is no exception to catch,
    which is why the caller has to be told.
    """

    model = _model(num_heads=4, embedding_dim=64)

    eight_head = ModelSpec.from_state_dict(model.state_dict(), {"num_heads": 8})

    # It loads without complaint - that is precisely the danger.
    eight_head.build().load_state_dict(model.state_dict())

    # So an unrecorded head count must be reported rather than assumed.
    assert ModelSpec.from_state_dict(model.state_dict()).heads_were_inferred


def test_nested_pretrain_metadata_is_understood():
    """training.pretrain records architecture under a 'config' key."""

    model = _model(num_heads=2, embedding_dim=64)

    spec = ModelSpec.from_state_dict(
        model.state_dict(), {"config": {"num_heads": 2}, "tokenizer": "kora_bpe_8192.json"}
    )

    assert spec.num_heads == 2
    assert not spec.heads_were_inferred
    assert spec.tokenizer_name == "kora_bpe_8192.json"


def test_weights_that_are_not_a_kora_model_are_rejected():
    linear = torch.nn.Linear(4, 4)

    with pytest.raises(IncompatibleCheckpoint):
        ModelSpec.from_state_dict(linear.state_dict())


def test_a_model_with_no_transformer_layers_is_rejected():
    state = {
        "token_embedding.weight": torch.zeros(10, 8),
        "position_embedding.weight": torch.zeros(4, 8),
    }

    with pytest.raises(IncompatibleCheckpoint):
        ModelSpec.from_state_dict(state)


# --- comparing and building ------------------------------------------


def test_differences_are_reported_field_by_field():
    a = ModelSpec(120, 32, 64, 4, 2)
    b = ModelSpec(575, 64, 128, 4, 3)

    differences = a.differences_from(b)

    assert len(differences) == 4
    assert any("vocab_size" in item for item in differences)
    assert any("context_length" in item for item in differences)


def test_identical_specs_report_no_differences():
    spec = ModelSpec(120, 32, 64, 4, 2)

    assert spec.differences_from(ModelSpec(120, 32, 64, 4, 2)) == []


def test_a_spec_builds_a_model_its_own_weights_fit():
    """The round trip that makes silent mismatch impossible."""

    original = _model(num_layers=3, embedding_dim=64, num_heads=4)
    state = original.state_dict()

    rebuilt = ModelSpec.from_state_dict(state, {"num_heads": 4}).build()
    rebuilt.load_state_dict(state)  # must not raise

    assert torch.equal(
        rebuilt.token_embedding.weight, original.token_embedding.weight
    )


# --- through the checkpoint manager ----------------------------------


def test_inspect_describes_a_saved_checkpoint(tmp_path):
    manager = CheckpointManager(directory=tmp_path)
    model = _model(num_layers=3)

    manager.save(
        model=model,
        optimizer=None,
        metadata={"num_heads": 4, "vocab_size": 120},
    )

    spec, metadata, state = manager.inspect()

    assert spec.num_layers == 3
    assert spec.vocab_size == 120
    assert metadata["num_heads"] == 4
    assert "token_embedding.weight" in state


def test_inspect_reads_a_legacy_bare_state_dict(tmp_path):
    """Checkpoints saved before metadata existed must still be usable."""

    manager = CheckpointManager(directory=tmp_path)
    model = _model()
    torch.save(model.state_dict(), tmp_path / "kora_0001.pt")

    spec, metadata, _state = manager.inspect()

    assert spec.vocab_size == 120
    assert metadata.get("legacy_checkpoint") is True
    assert spec.heads_were_inferred
