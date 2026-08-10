"""What architecture a set of weights actually needs.

The failure this module exists to prevent
-----------------------------------------
``core.kora`` used to build the model from ``config.settings`` and then
load whichever checkpoint was newest into it. When the two disagreed,
``load_state_dict`` raised, the error was swallowed into the audit log,
and Kora carried on answering Ella with **randomly initialised weights**.
The output is fluent-looking garbage, and nothing on screen said why.

The README documents this as a footgun Ella has to avoid by hand:
"``KORA_MODEL_PROFILE`` must match whatever profile a checkpoint was
trained with, or ... loading will silently fail". A checkpoint that
knows its own shape removes the footgun instead of documenting it.

Why shapes, not metadata
------------------------
Metadata can be absent (legacy checkpoints are a bare ``state_dict``),
stale, or wrong. Tensor shapes cannot - they *are* the model. So the
spec is read from the weights themselves, and metadata is used only for
the one value shapes cannot reveal.

That value is ``num_heads``, and it is the dangerous one. Attention
packs its projections as ``3*d x d`` regardless of how many heads split
that ``d``, so a checkpoint trained with 4 heads loads *cleanly* into an
8-head model and then computes something else entirely. There is no
exception to catch. It is the only architectural parameter that can be
wrong without failing loudly, which is why ``heads_were_inferred``
exists and why the caller is expected to surface it.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any

_LAYER_INDEX = re.compile(r"transformer\.layers\.(\d+)\.")

#: Tried in order when metadata does not record num_heads. Small models
#: in this project have always used 4; the rest are here so an inferred
#: value at least divides the embedding dimension.
_HEAD_CANDIDATES: tuple[int, ...] = (4, 8, 2, 16, 1)


class IncompatibleCheckpoint(RuntimeError):
    """Raised when weights cannot be loaded into the requested model."""


@dataclass(frozen=True)
class ModelSpec:
    """The architecture one set of weights was trained with."""

    vocab_size: int
    context_length: int
    embedding_dim: int
    num_heads: int
    num_layers: int

    #: True when num_heads came from a guess rather than from the
    #: checkpoint. A guess that is wrong produces a model that loads
    #: without error and answers incorrectly, so callers must say so.
    heads_were_inferred: bool = False

    #: Tokenizer this checkpoint was trained against, when recorded.
    #: A model is only meaningful paired with the vocabulary it learned.
    tokenizer_name: str | None = None

    def describe(self) -> str:
        return (
            f"vocab {self.vocab_size}, context {self.context_length}, "
            f"dim {self.embedding_dim}, {self.num_heads} heads, "
            f"{self.num_layers} layers"
        )

    def differences_from(self, other: "ModelSpec") -> list[str]:
        """Human-readable mismatches between two specs."""

        fields = (
            "vocab_size",
            "context_length",
            "embedding_dim",
            "num_heads",
            "num_layers",
        )

        return [
            f"{field}: checkpoint has {getattr(self, field)}, "
            f"model expects {getattr(other, field)}"
            for field in fields
            if getattr(self, field) != getattr(other, field)
        ]

    def build(self, dropout: float = 0.1) -> Any:
        """Construct a model this spec fits."""

        from brain.architecture import Kora

        return Kora(
            vocab_size=self.vocab_size,
            context_length=self.context_length,
            embedding_dim=self.embedding_dim,
            num_heads=self.num_heads,
            num_layers=self.num_layers,
            dropout=dropout,
        )

    # --- construction -------------------------------------------------

    @classmethod
    def from_settings(cls) -> "ModelSpec":
        """The spec described by ``config.settings`` right now."""

        from config.settings import (
            CONTEXT_LENGTH,
            EMBEDDING_DIM,
            NUM_HEADS,
            NUM_LAYERS,
            VOCAB_SIZE,
        )

        return cls(
            vocab_size=VOCAB_SIZE,
            context_length=CONTEXT_LENGTH,
            embedding_dim=EMBEDDING_DIM,
            num_heads=NUM_HEADS,
            num_layers=NUM_LAYERS,
        )

    @staticmethod
    def _heads_from_metadata(metadata: dict[str, Any] | None) -> int | None:
        """Pull num_heads out of either metadata dialect."""

        if not metadata:
            return None

        if isinstance(metadata.get("num_heads"), int):
            return metadata["num_heads"]

        # training.pretrain nests its architecture under "config".
        config = metadata.get("config")

        if isinstance(config, dict) and isinstance(config.get("num_heads"), int):
            return config["num_heads"]

        return None

    @staticmethod
    def _tokenizer_from_metadata(metadata: dict[str, Any] | None) -> str | None:
        if not metadata:
            return None

        name = metadata.get("tokenizer")

        return name if isinstance(name, str) and name else None

    @classmethod
    def from_state_dict(
        cls,
        state: dict[str, Any],
        metadata: dict[str, Any] | None = None,
    ) -> "ModelSpec":
        """Read the architecture out of the weights themselves."""

        try:
            vocab_size, embedding_dim = tuple(state["token_embedding.weight"].shape)
            context_length = int(state["position_embedding.weight"].shape[0])
        except (KeyError, ValueError, TypeError) as error:
            raise IncompatibleCheckpoint(
                "These weights are not a Kora model: expected "
                "'token_embedding.weight' and 'position_embedding.weight'. "
                f"({type(error).__name__})"
            ) from error

        layer_indices = {
            int(match.group(1))
            for key in state
            if (match := _LAYER_INDEX.search(key))
        }

        if not layer_indices:
            raise IncompatibleCheckpoint(
                "These weights contain no transformer layers."
            )

        num_layers = max(layer_indices) + 1

        recorded_heads = cls._heads_from_metadata(metadata)
        heads_were_inferred = recorded_heads is None

        if recorded_heads and int(embedding_dim) % recorded_heads == 0:
            num_heads = recorded_heads
        else:
            # Shapes cannot tell us. Pick the first candidate that at
            # least divides the embedding dimension so the model can be
            # constructed, and let the caller warn about it.
            heads_were_inferred = True
            num_heads = next(
                (h for h in _HEAD_CANDIDATES if int(embedding_dim) % h == 0),
                1,
            )

        return cls(
            vocab_size=int(vocab_size),
            context_length=int(context_length),
            embedding_dim=int(embedding_dim),
            num_heads=int(num_heads),
            num_layers=int(num_layers),
            heads_were_inferred=heads_were_inferred,
            tokenizer_name=cls._tokenizer_from_metadata(metadata),
        )
