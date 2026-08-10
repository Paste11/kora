from __future__ import annotations

import re
from pathlib import Path

from tokenizers import Tokenizer
from tokenizers.decoders import ByteLevel as ByteLevelDecoder
from tokenizers.models import BPE
from tokenizers.pre_tokenizers import ByteLevel
from tokenizers.trainers import BpeTrainer

from config.settings import (
    COMPILED_DATASET_FILE,
    TOKENIZER_FILE,
)
from training.build_corpus import build_corpus


TARGET_VOCAB_SIZE = 1200


def update_settings_vocab_size(
    vocab_size: int,
) -> None:
    settings_file = (
        Path(__file__)
        .resolve()
        .parents[1]
        / "config"
        / "settings.py"
    )

    content = settings_file.read_text(
        encoding="utf-8"
    )

    updated = re.sub(
        r"VOCAB_SIZE\s*=\s*\d+",
        f"VOCAB_SIZE = {vocab_size}",
        content,
    )

    settings_file.write_text(
        updated,
        encoding="utf-8",
    )


def main() -> None:
    if not COMPILED_DATASET_FILE.exists():
        build_corpus()

    tokenizer = Tokenizer(
        BPE(
            unk_token="[UNK]",
        )
    )

    tokenizer.pre_tokenizer = ByteLevel(
        add_prefix_space=False,
    )

    tokenizer.decoder = ByteLevelDecoder()

    trainer = BpeTrainer(
        vocab_size=TARGET_VOCAB_SIZE,
        min_frequency=1,
        special_tokens=[
            "[PAD]",
            "[UNK]",
            "[BOS]",
            "[EOS]",
        ],
    )

    tokenizer.train(
        files=[
            str(COMPILED_DATASET_FILE)
        ],
        trainer=trainer,
    )

    TOKENIZER_FILE.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    tokenizer.save(
        str(TOKENIZER_FILE)
    )

    actual_vocab_size = (
        tokenizer.get_vocab_size()
    )

    update_settings_vocab_size(
        actual_vocab_size
    )

    test_text = (
        "Ella: Hello, Kora.\n"
        "Kora: Hey Ella."
    )

    encoded = tokenizer.encode(
        test_text
    )

    print(
        f"Tokenizer saved: {TOKENIZER_FILE}"
    )
    print(
        f"Vocabulary size: {actual_vocab_size}"
    )
    print(
        f"Test tokens: {encoded.tokens}"
    )
    print(
        "Decoded:"
    )
    print(
        tokenizer.decode(encoded.ids)
    )
    print(
        "\nRestart Python before training "
        "so the updated VOCAB_SIZE is loaded."
    )


if __name__ == "__main__":
    main()