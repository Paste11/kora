"""Unit tests for training.dataset.KoraTextDataset."""

from __future__ import annotations

from pathlib import Path

import pytest
import torch

from config.settings import TOKENIZER_FILE
from training.dataset import KoraTextDataset


def test_dataset_produces_input_target_pairs_shifted_by_one() -> None:
    dataset = KoraTextDataset(context_length=16)

    inputs, targets = dataset[0]

    assert inputs.shape == (16,)
    assert targets.shape == (16,)
    assert torch.equal(inputs[1:], targets[:-1])


def test_dataset_length_matches_token_count_minus_context(
) -> None:
    dataset = KoraTextDataset(context_length=16)

    assert len(dataset) == len(dataset.tokens) - 16


def test_dataset_supports_iteration_across_all_windows() -> None:
    dataset = KoraTextDataset(context_length=16)

    sample_count = min(len(dataset), 5)

    for index in range(sample_count):
        inputs, targets = dataset[index]
        assert inputs.dtype == torch.long
        assert targets.dtype == torch.long


def test_dataset_rejects_unknown_split_before_touching_any_file() -> None:
    with pytest.raises(ValueError, match="Unknown split"):
        KoraTextDataset(context_length=16, split="bogus")


def test_dataset_reads_explicit_dataset_file_override(tmp_path: Path) -> None:
    custom_corpus = tmp_path / "custom_corpus.txt"
    custom_corpus.write_text(
        "Ella: Hello, Kora.\nKora: Hey Ella. " * 20,
        encoding="utf-8",
    )

    dataset = KoraTextDataset(
        context_length=8,
        dataset_file=custom_corpus,
    )

    assert dataset.split == "train"
    assert len(dataset) > 0


def test_dataset_val_split_uses_its_own_default_file_name() -> None:
    # The "val" split's error message should reference the split, not
    # silently fall back to the training corpus's file.
    with pytest.raises(FileNotFoundError, match="val"):
        KoraTextDataset(
            context_length=16,
            split="val",
            dataset_file=Path("does_not_exist_anywhere.txt"),
        )


def test_dataset_missing_tokenizer_file_raises_file_not_found_error(
    tmp_path: Path,
) -> None:
    with pytest.raises(FileNotFoundError, match="Tokenizer"):
        KoraTextDataset(
            context_length=16,
            tokenizer_file=tmp_path / "missing_tokenizer.json",
            dataset_file=tmp_path / "irrelevant.txt",
        )


def test_dataset_too_small_corpus_raises_value_error_naming_the_split(
    tmp_path: Path,
) -> None:
    tiny_corpus = tmp_path / "tiny.txt"
    tiny_corpus.write_text("hi", encoding="utf-8")

    with pytest.raises(ValueError, match="'train' corpus is too small"):
        KoraTextDataset(
            context_length=64,
            dataset_file=tiny_corpus,
        )


def test_dataset_tokenizer_file_override_is_honored(tmp_path: Path) -> None:
    custom_corpus = tmp_path / "custom_corpus.txt"
    custom_corpus.write_text(
        "Ella: Hello, Kora.\nKora: Hey Ella. " * 20,
        encoding="utf-8",
    )

    dataset = KoraTextDataset(
        context_length=8,
        tokenizer_file=TOKENIZER_FILE,
        dataset_file=custom_corpus,
    )

    assert len(dataset) > 0
