"""Turn the bulk corpus into something this laptop can actually train on.

``training.dataset.KoraTextDataset`` reads its whole corpus into one
string, encodes it in a single call, and holds every token in an int64
tensor. At 5,534 tokens that is completely reasonable. At 150,000,000 it
needs roughly 1.2 GB for the tensor alone, plus whatever the tokenizer
allocates encoding a 600 MB string in one go, on a machine with 3.8 GB
free. It would not survive the attempt.

So bulk data takes a different path: encode once, ahead of time, into a
flat ``uint16`` file, then memory-map it at training time. The operating
system pages in only the windows actually being read, so a 150M-token
corpus costs almost no resident memory. ``uint16`` is safe because the
vocabulary is capped well under 65,535 - asserted below rather than
assumed.

Two things this deliberately does **not** do:

- It does not touch ``tokenizer/kora_tokenizer.json``. That 575-token
  vocabulary is what ``checkpoints/kora_0001.pt`` was trained against,
  and overwriting it would silently invalidate the only working
  checkpoint on disk. The new vocabulary is a new file.
- It does not rewrite ``VOCAB_SIZE`` in ``config/settings.py`` the way
  ``tokenizer/train_tokenizer.py`` does, for the same reason. The
  pretraining path carries its own vocabulary size in the sidecar
  metadata written next to the ``.bin``.

    python -m training.tokenize_corpus
    python -m training.tokenize_corpus --vocab-size 8192 --sample-mb 100
"""

from __future__ import annotations

import argparse
import json
from collections.abc import Iterator
from pathlib import Path

import numpy as np

from config.settings import DATASET_DIRECTORY, TOKENIZER_DIRECTORY

SOURCES_DIRECTORY = DATASET_DIRECTORY / "sources"
PRETRAIN_DIRECTORY = DATASET_DIRECTORY / "pretrain"

#: Text read per encode call. Big enough to amortize the call overhead,
#: small enough that peak memory stays flat regardless of corpus size.
ENCODE_CHUNK_CHARS = 4 * 1024**2

#: Fraction of tokens held out. Small in ratio but large in absolute
#: terms - 0.5% of 150M tokens is still 750,000, far more than enough
#: for a stable validation signal, and every token spent on validation
#: is a token not spent learning.
VALIDATION_FRACTION = 0.005


def source_files() -> list[Path]:
    """Every bulk text file, in a stable order."""

    if not SOURCES_DIRECTORY.exists():
        return []

    return sorted(SOURCES_DIRECTORY.glob("*.txt"))


def _sample_for_training(files: list[Path], sample_bytes: int) -> Path:
    """Write a capped sample used only to induce the vocabulary.

    BPE merges are learned from statistics, and the statistics of 100 MB
    of English are indistinguishable from those of 600 MB. Training the
    tokenizer on a sample keeps peak memory in a range this machine has,
    and costs nothing in vocabulary quality.
    """

    # Created here rather than relying on a later stage: this is the
    # first thing in the pipeline that writes, and encode_corpus - which
    # used to be the only mkdir - does not run until after this returns.
    PRETRAIN_DIRECTORY.mkdir(parents=True, exist_ok=True)

    sample_path = PRETRAIN_DIRECTORY / "tokenizer_sample.txt"
    per_file = max(1, sample_bytes // max(1, len(files)))
    written = 0

    with sample_path.open("w", encoding="utf-8") as out:
        for path in files:
            with path.open("r", encoding="utf-8", errors="replace") as handle:
                text = handle.read(per_file)

            out.write(text)
            out.write("\n\n")
            written += len(text)

    print(f"  vocabulary sample: {written / 1024**2:,.0f} MB from {len(files)} files")

    return sample_path


def train_tokenizer(files: list[Path], vocab_size: int, sample_bytes: int) -> Path:
    """Train a byte-level BPE vocabulary over the bulk corpus."""

    from tokenizers import Tokenizer
    from tokenizers.decoders import ByteLevel as ByteLevelDecoder
    from tokenizers.models import BPE
    from tokenizers.pre_tokenizers import ByteLevel
    from tokenizers.trainers import BpeTrainer

    output = TOKENIZER_DIRECTORY / f"kora_bpe_{vocab_size}.json"

    if output.exists():
        print(f"  tokenizer already present: {output.name}")
        return output

    sample = _sample_for_training(files, sample_bytes)

    tokenizer = Tokenizer(BPE(unk_token="[UNK]"))
    tokenizer.pre_tokenizer = ByteLevel(add_prefix_space=False)
    tokenizer.decoder = ByteLevelDecoder()

    # Same special tokens, in the same order, as the original 575-token
    # vocabulary. Keeping the ids stable means brain/ code that looks up
    # "[EOS]" by name keeps working against either tokenizer.
    trainer = BpeTrainer(
        vocab_size=vocab_size,
        min_frequency=2,
        special_tokens=["[PAD]", "[UNK]", "[BOS]", "[EOS]"],
    )

    print(f"  training BPE to {vocab_size:,} tokens (this takes a few minutes)")
    tokenizer.train(files=[str(sample)], trainer=trainer)

    TOKENIZER_DIRECTORY.mkdir(parents=True, exist_ok=True)
    tokenizer.save(str(output))
    sample.unlink(missing_ok=True)

    print(f"  saved {output.name} ({tokenizer.get_vocab_size():,} tokens)")

    return output


def _read_chunks(path: Path) -> Iterator[str]:
    """Stream a file in chunks that end on a line boundary."""

    with path.open("r", encoding="utf-8", errors="replace") as handle:
        remainder = ""

        while True:
            block = handle.read(ENCODE_CHUNK_CHARS)

            if not block:
                if remainder:
                    yield remainder
                return

            block = remainder + block
            cut = block.rfind("\n")

            if cut == -1:
                remainder = block
                continue

            remainder = block[cut + 1:]
            yield block[: cut + 1]


def encode_corpus(tokenizer_file: Path, files: list[Path]) -> tuple[Path, Path, dict]:
    """Encode every source file into flat uint16 token files."""

    from tokenizers import Tokenizer

    tokenizer = Tokenizer.from_file(str(tokenizer_file))
    vocab_size = tokenizer.get_vocab_size()

    if vocab_size > np.iinfo(np.uint16).max:
        raise ValueError(
            f"Vocabulary of {vocab_size:,} does not fit in uint16. "
            "Widen the dtype here and in training.pretrain before continuing."
        )

    PRETRAIN_DIRECTORY.mkdir(parents=True, exist_ok=True)
    train_path = PRETRAIN_DIRECTORY / "train.bin"
    val_path = PRETRAIN_DIRECTORY / "val.bin"

    total = 0

    # One pass, appending as we go: the whole point is never holding the
    # corpus in memory at once.
    with train_path.open("wb") as out:
        for path in files:
            file_tokens = 0

            for chunk in _read_chunks(path):
                ids = tokenizer.encode(chunk).ids

                if not ids:
                    continue

                np.asarray(ids, dtype=np.uint16).tofile(out)
                file_tokens += len(ids)
                total += len(ids)

                print(f"    {total / 1e6:,.1f}M tokens", end="\r", flush=True)

            print(f"    {path.name}: {file_tokens / 1e6:,.1f}M tokens" + " " * 12)

    # Split by moving a tail slice into the validation file. Held-out
    # text must be contiguous and unseen, and the tail is the cheapest
    # such slice to carve off a flat file.
    validation_tokens = int(total * VALIDATION_FRACTION)

    if validation_tokens > 0:
        data = np.memmap(train_path, dtype=np.uint16, mode="r")
        data[-validation_tokens:].tofile(val_path)

        keep = total - validation_tokens
        del data

        # Truncate in place rather than rewriting the file.
        with train_path.open("r+b") as handle:
            handle.truncate(keep * np.dtype(np.uint16).itemsize)

        total = keep

    metadata = {
        "tokenizer": tokenizer_file.name,
        "vocab_size": vocab_size,
        "dtype": "uint16",
        "train_tokens": total,
        "val_tokens": validation_tokens,
        "sources": [path.name for path in files],
    }

    (PRETRAIN_DIRECTORY / "meta.json").write_text(
        json.dumps(metadata, indent=2), encoding="utf-8"
    )

    return train_path, val_path, metadata


def main() -> int:
    parser = argparse.ArgumentParser(description="Prepare the pretraining corpus.")
    parser.add_argument("--vocab-size", type=int, default=8192)
    parser.add_argument(
        "--sample-mb",
        type=int,
        default=100,
        help="Text sampled to induce the vocabulary. Default 100 MB.",
    )
    arguments = parser.parse_args()

    files = source_files()

    if not files:
        print(
            f"No bulk text in {SOURCES_DIRECTORY}.\n"
            "Run: python -m training.fetch_corpus"
        )
        return 1

    size = sum(path.stat().st_size for path in files)
    print(f"Bulk corpus: {len(files)} files, {size / 1024**2:,.1f} MB")

    tokenizer_file = train_tokenizer(
        files, arguments.vocab_size, arguments.sample_mb * 1024**2
    )

    print("  encoding corpus")
    _train, _val, metadata = encode_corpus(tokenizer_file, files)

    print()
    print(f"train tokens : {metadata['train_tokens']:,}")
    print(f"val tokens   : {metadata['val_tokens']:,}")
    print(f"vocab size   : {metadata['vocab_size']:,}")
    print(f"written to   : {PRETRAIN_DIRECTORY}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
