"""The bulk-training pipeline, tested where it is cheap to test.

An unattended overnight run that dies at 01:00 on a text-cleaning bug
costs a whole night. These tests cover the pure functions in that path -
markup stripping, chunk boundaries, batch shapes, the learning-rate
schedule - so the expensive part is the only part left to go wrong.

Nothing here downloads anything or touches datasets/.
"""

from __future__ import annotations

import numpy as np
import pytest

from training import tokenize_corpus
from training.fetch_corpus import (
    _clean_gutenberg,
    _clean_tinystories,
    _clean_wikipedia,
    _strip_templates,
)
from training.pretrain import TrainConfig, learning_rate_at, sample_batch
from training.tokenize_corpus import _read_chunks


# --- fetch_corpus: normalizers ---------------------------------------


def test_gutenberg_header_and_footer_are_stripped():
    raw = (
        "The Project Gutenberg eBook of Something\n"
        "Licence blah blah, do not train on this bit.\n"
        "*** START OF THE PROJECT GUTENBERG EBOOK SOMETHING ***\n"
        "It was a bright cold day in April.\n"
        "*** END OF THE PROJECT GUTENBERG EBOOK SOMETHING ***\n"
        "More licence boilerplate."
    )

    cleaned = _clean_gutenberg(raw)

    assert cleaned == "It was a bright cold day in April."


def test_gutenberg_text_without_markers_survives_intact():
    """A book missing the markers must not come back empty."""

    raw = "Just the text, no markers anywhere."

    assert _clean_gutenberg(raw) == raw


def test_tinystories_separator_becomes_a_paragraph_break():
    raw = "First story.<|endoftext|>Second story."
    cleaned = _clean_tinystories(raw)

    assert "<|endoftext|>" not in cleaned
    assert "First story." in cleaned
    assert "Second story." in cleaned


def test_nested_templates_are_fully_removed():
    """Wikitext templates nest; a single regex pass leaves debris."""

    raw = "Text {{outer {{inner}} still outer}} more text"

    assert _strip_templates(raw).strip() == "Text  more text".strip()


@pytest.mark.parametrize(
    "raw,expected_in,expected_out",
    [
        ("[[Dog|dogs]] are nice", "dogs are nice", "[["),
        ("[[Cat]] sleeps", "Cat sleeps", "[["),
        ("[[File:X.jpg|thumb|caption]]Real text", "Real text", "File:"),
        ("A<ref>citation noise</ref>B", "AB", "citation"),
        ("'''bold''' and ''italic''", "bold and italic", "'''"),
        ("== Heading ==\nBody", "Heading", "=="),
        ("Before{|\n| table junk\n|}After", "Before", "table junk"),
    ],
)
def test_wikipedia_markup_is_reduced_to_prose(raw, expected_in, expected_out):
    cleaned = _clean_wikipedia(raw)

    assert expected_in in cleaned
    assert expected_out not in cleaned


def test_wikipedia_cleaning_leaves_ordinary_prose_alone():
    raw = "Kora is a program. It runs on a laptop."

    assert _clean_wikipedia(raw) == raw


def test_file_links_containing_nested_links_are_fully_removed():
    """The bug that put 'flowers in April.]]' into the first extraction.

    Captions routinely contain their own wiki links. A regex bounded by
    [^\\]]* stops at the first ']', so the caption text and a stray ']]'
    survive into the corpus as if they were prose.
    """

    raw = "[[File:Spring.jpg|thumb|[[Tulip|Tulips]] in April.]]Real prose here."

    cleaned = _clean_wikipedia(raw)

    assert cleaned == "Real prose here."
    assert "]]" not in cleaned
    assert "April" not in cleaned


def test_unclosed_brackets_do_not_swallow_the_article():
    """Malformed markup must cost a stray bracket, not the whole page."""

    raw = "[[File:Broken.jpg|thumb|never closed. Important sentence follows."

    assert "Important sentence follows." in _clean_wikipedia(raw)


def test_ordinary_links_survive_media_stripping():
    raw = "The [[Dog|dog]] barked at the [[Cat]]."

    cleaned = _clean_wikipedia(raw)

    assert cleaned == "The dog barked at the Cat."


# --- tokenize_corpus: streaming boundaries ---------------------------


def test_read_chunks_reassembles_the_original_file(tmp_path):
    """Chunking must not lose or duplicate a single byte."""

    original = "".join(f"line number {index}\n" for index in range(5000))
    path = tmp_path / "corpus.txt"
    path.write_text(original, encoding="utf-8")

    assert "".join(_read_chunks(path)) == original


def test_read_chunks_splits_on_line_boundaries(tmp_path):
    """A chunk cut mid-token would corrupt the encoding at every seam."""

    path = tmp_path / "corpus.txt"
    path.write_text("".join(f"line {i}\n" for i in range(5000)), encoding="utf-8")

    chunks = list(_read_chunks(path))

    for chunk in chunks[:-1]:
        assert chunk.endswith("\n")


def test_read_chunks_handles_a_file_with_no_newline(tmp_path):
    path = tmp_path / "corpus.txt"
    path.write_text("no trailing newline at all", encoding="utf-8")

    assert list(_read_chunks(path)) == ["no trailing newline at all"]


def test_read_chunks_on_an_empty_file_yields_nothing(tmp_path):
    path = tmp_path / "empty.txt"
    path.write_text("", encoding="utf-8")

    assert list(_read_chunks(path)) == []


def test_sampling_creates_its_output_directory(tmp_path, monkeypatch):
    """The bug that killed the first overnight launch.

    _sample_for_training is the first thing in the pipeline that writes,
    but the only mkdir lived in encode_corpus, which does not run until
    after tokenizer training finishes. On a clean checkout - where
    datasets/pretrain/ does not exist yet - stage 2 died instantly with
    FileNotFoundError, three minutes into a six-hour run.
    """

    corpus = tmp_path / "corpus.txt"
    corpus.write_text("some training text\n" * 100, encoding="utf-8")

    missing = tmp_path / "does" / "not" / "exist"
    assert not missing.exists()

    monkeypatch.setattr(tokenize_corpus, "PRETRAIN_DIRECTORY", missing)

    sample = tokenize_corpus._sample_for_training([corpus], 1024)

    assert sample.exists()
    assert sample.read_text(encoding="utf-8").strip()


# --- pretrain: batching ----------------------------------------------


def test_sample_batch_shapes_match_the_config():
    tokens = np.arange(10_000, dtype=np.uint16)
    generator = np.random.default_rng(0)

    inputs, targets = sample_batch(tokens, 4, 32, generator)

    assert inputs.shape == (4, 32)
    assert targets.shape == (4, 32)


def test_targets_are_inputs_shifted_by_one():
    """Next-token prediction: target[i] must be input[i+1]."""

    tokens = np.arange(10_000, dtype=np.uint16)
    generator = np.random.default_rng(0)

    inputs, targets = sample_batch(tokens, 2, 16, generator)

    assert (targets[:, :-1] == inputs[:, 1:]).all()


def test_sample_batch_never_reads_past_the_end():
    """The last valid offset must still leave room for the shifted target."""

    tokens = np.arange(200, dtype=np.uint16)
    generator = np.random.default_rng(1)

    for _ in range(200):
        inputs, targets = sample_batch(tokens, 4, 32, generator)

        assert inputs.max() < 200
        assert targets.max() < 200


def test_sample_batch_is_deterministic_for_a_seed():
    tokens = np.arange(10_000, dtype=np.uint16)

    first, _ = sample_batch(tokens, 4, 16, np.random.default_rng(7))
    second, _ = sample_batch(tokens, 4, 16, np.random.default_rng(7))

    assert (first == second).all()


# --- pretrain: learning rate schedule --------------------------------


def test_learning_rate_warms_up_from_near_zero():
    config = TrainConfig(learning_rate=1e-3, warmup_steps=100)

    assert learning_rate_at(0, 10_000, config) < config.learning_rate
    assert learning_rate_at(99, 10_000, config) == pytest.approx(config.learning_rate)


def test_learning_rate_increases_monotonically_through_warmup():
    config = TrainConfig(learning_rate=1e-3, warmup_steps=100)
    values = [learning_rate_at(step, 10_000, config) for step in range(100)]

    assert values == sorted(values)


def test_learning_rate_decays_after_warmup_and_never_hits_zero():
    """Cosine to a floor, not to zero - a dead LR stops learning entirely."""

    config = TrainConfig(learning_rate=1e-3, warmup_steps=100)

    mid = learning_rate_at(5_000, 10_000, config)
    end = learning_rate_at(10_000, 10_000, config)

    assert end < mid < config.learning_rate
    assert end > 0


def test_learning_rate_is_clamped_past_the_planned_end():
    """Running longer than --max-steps must not produce a negative LR."""

    config = TrainConfig(learning_rate=1e-3, warmup_steps=100)

    assert learning_rate_at(50_000, 10_000, config) > 0
