from __future__ import annotations

from pathlib import Path

import torch
from tokenizers import Tokenizer
from torch.utils.data import Dataset

from config.settings import (
    COMPILED_DATASET_FILE,
    COMPILED_VALIDATION_DATASET_FILE,
    CONTEXT_LENGTH,
    TOKENIZER_FILE,
)

# Which pre-built corpus file each split reads by default. "val" is the
# held-out corpus training.build_corpus.build_corpus writes *before*
# repeating training chunks, so it never contains text that also
# appears in "train".
_SPLIT_DATASET_FILES: dict[str, Path] = {
    "train": COMPILED_DATASET_FILE,
    "val": COMPILED_VALIDATION_DATASET_FILE,
}


class KoraTextDataset(Dataset):
    """A sliding-window next-token-prediction dataset over a compiled corpus.

    ``split`` selects which pre-built corpus file to read by default
    ("train" or "val"). ``dataset_file``/``tokenizer_file`` override the
    file(s) actually read - regardless of ``split`` - which lets tests
    (or an alternate corpus) avoid touching the project's real files.
    """

    def __init__(
        self,
        context_length: int = CONTEXT_LENGTH,
        split: str = "train",
        tokenizer_file: Path | None = None,
        dataset_file: Path | None = None,
    ) -> None:
        if split not in _SPLIT_DATASET_FILES:
            raise ValueError(
                f"Unknown split '{split}'. Valid options: "
                f"{', '.join(sorted(_SPLIT_DATASET_FILES))}."
            )

        resolved_tokenizer_file = tokenizer_file or TOKENIZER_FILE
        resolved_dataset_file = dataset_file or _SPLIT_DATASET_FILES[split]

        if not resolved_tokenizer_file.exists():
            raise FileNotFoundError(
                f"Tokenizer not found: {resolved_tokenizer_file}"
            )

        if not resolved_dataset_file.exists():
            raise FileNotFoundError(
                f"Compiled '{split}' dataset not found "
                f"({resolved_dataset_file}). Run:\n"
                "python -m training.build_corpus"
            )

        self.context_length = context_length
        self.split = split

        self.tokenizer = Tokenizer.from_file(
            str(resolved_tokenizer_file)
        )

        text = resolved_dataset_file.read_text(
            encoding="utf-8",
        )

        token_ids = self.tokenizer.encode(
            text
        ).ids

        if len(token_ids) <= context_length:
            raise ValueError(
                f"'{split}' corpus is too small for context length "
                f"{context_length} ({len(token_ids)} tokens available)."
            )

        self.tokens = torch.tensor(
            token_ids,
            dtype=torch.long,
        )

    def __len__(self) -> int:
        return (
            len(self.tokens)
            - self.context_length
        )

    def __getitem__(
        self,
        index: int,
    ) -> tuple[
        torch.Tensor,
        torch.Tensor,
    ]:
        inputs = self.tokens[
            index:
            index + self.context_length
        ]

        targets = self.tokens[
            index + 1:
            index + self.context_length + 1
        ]

        return inputs, targets
