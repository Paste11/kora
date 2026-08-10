"""Unit tests for training.build_corpus._split_chunks.

These tests exercise only the pure chunk-splitting helper - no file
I/O, no tokenizer, and no access to the real datasets/ directory or
memory database, since build_corpus() itself reads those through
module-level config paths that are not (yet) injectable.
"""

from __future__ import annotations

from training.build_corpus import _split_chunks


def _chunks(count: int) -> list[str]:
    return [f"chunk-{index}" for index in range(count)]


def test_split_chunks_returns_everything_as_train_when_fraction_is_zero() -> None:
    chunks = _chunks(10)

    train, validation = _split_chunks(chunks, validation_fraction=0.0)

    assert train == chunks
    assert validation == []


def test_split_chunks_returns_everything_as_train_when_fewer_than_two_chunks() -> None:
    train, validation = _split_chunks(["only-chunk"], validation_fraction=0.5)

    assert train == ["only-chunk"]
    assert validation == []

    train, validation = _split_chunks([], validation_fraction=0.5)

    assert train == []
    assert validation == []


def test_split_chunks_never_empties_the_training_set() -> None:
    chunks = _chunks(4)

    train, validation = _split_chunks(chunks, validation_fraction=0.99)

    assert len(train) >= 1
    assert len(validation) == len(chunks) - len(train)


def test_split_chunks_produces_no_overlap_and_covers_every_chunk() -> None:
    chunks = _chunks(20)

    train, validation = _split_chunks(chunks, validation_fraction=0.15)

    assert set(train).isdisjoint(set(validation))
    assert sorted(train + validation) == sorted(chunks)
    assert len(validation) == max(1, round(20 * 0.15))


def test_split_chunks_is_deterministic_across_calls() -> None:
    chunks = _chunks(15)

    first_train, first_validation = _split_chunks(chunks, validation_fraction=0.2)
    second_train, second_validation = _split_chunks(chunks, validation_fraction=0.2)

    assert first_train == second_train
    assert first_validation == second_validation


def test_split_chunks_preserves_original_relative_order_within_each_split() -> None:
    chunks = _chunks(12)

    train, validation = _split_chunks(chunks, validation_fraction=0.3)

    # Each split's contents must appear in the same order they did in
    # the original chunk list, not hash-sorted order.
    assert train == [chunk for chunk in chunks if chunk in train]
    assert validation == [chunk for chunk in chunks if chunk in validation]


def test_split_chunks_selection_depends_on_content_not_position() -> None:
    # Swapping two chunks' positions should move their split assignment
    # with them, proving selection is content-hash based rather than
    # index based.
    chunks = _chunks(10)
    train_a, validation_a = _split_chunks(chunks, validation_fraction=0.3)

    reversed_chunks = list(reversed(chunks))
    train_b, validation_b = _split_chunks(reversed_chunks, validation_fraction=0.3)

    assert set(validation_a) == set(validation_b)
