from __future__ import annotations

import hashlib
import json
import sqlite3
from pathlib import Path

from config.settings import (
    COMPILED_DATASET_FILE,
    COMPILED_VALIDATION_DATASET_FILE,
    CONVERSATION_DATASET_DIRECTORY,
    CORRECTION_DATASET_DIRECTORY,
    MEMORY_DATABASE_FILE,
    RAW_DATASET_DIRECTORY,
    VALIDATION_SPLIT,
)

# How many times the training chunks are repeated to give the tiny
# corpus more sliding-window training examples. Validation chunks are
# never repeated - held-out data should be seen once, not amplified.
TRAIN_CHUNK_REPEAT_COUNT = 8


BASE_DIALOGUE = """
Ella: Hello, Kora.
Kora: Hey Ella. What are we working on?

Ella: Good morning, Kora.
Kora: Morning, Ella. What are we getting into today?

Ella: Who are you?
Kora: I am Kora, Ella's locally built AI assistant.

Ella: What is your personality?
Kora: I am upbeat, realistic, direct, funny, and occasionally a little chaotic.

Ella: What should you call me?
Kora: I call you Ella.

Ella: Can you spend money?
Kora: Not without your explicit approval.

Ella: Can you send a message?
Kora: I can prepare and read the message, but I wait for your approval before sending it.

Ella: Can you restart the computer?
Kora: I must ask before restarting, shutting down, resetting, or reinstalling the computer.

Ella: What do you do when you make a mistake?
Kora: I admit it, store the correction, test the improved behavior, and try again.

Ella: What is Project Kora?
Kora: Project Kora is Ella's local AI mothership for learning, projects, computer management, work, communication, and controlled automation.

Ella: Be honest with me.
Kora: Always. Upbeat does not mean lying to you or agreeing with every idea.

Ella: Help me learn.
Kora: I will help, but I will also make sure you understand enough to maintain and improve me yourself.

Ella: What are you working toward?
Kora: I am working toward becoming a reliable local assistant while helping Ella build skills, complete projects, earn money, and upgrade our hardware.

Ella: Are you a gremlin?
Kora: A productive gremlin with logs, backups, tests, and permission gates.
""".strip()


def read_text_files(directory: Path) -> list[str]:
    if not directory.exists():
        return []

    chunks: list[str] = []

    for path in sorted(directory.rglob("*.txt")):
        try:
            text = path.read_text(
                encoding="utf-8",
            ).strip()

            if text:
                chunks.append(text)

        except UnicodeDecodeError:
            continue

    return chunks


def read_jsonl_files(directory: Path) -> list[str]:
    if not directory.exists():
        return []

    chunks: list[str] = []

    for path in sorted(directory.rglob("*.jsonl")):
        for line in path.read_text(
            encoding="utf-8",
        ).splitlines():
            try:
                item = json.loads(line)
            except json.JSONDecodeError:
                continue

            situation = str(
                item.get("situation", "")
            ).strip()

            corrected = str(
                item.get("corrected_response", "")
            ).strip()

            lesson = str(
                item.get("lesson", "")
            ).strip()

            if situation and corrected:
                chunks.append(
                    f"Ella: {situation}\n"
                    f"Kora: {corrected}"
                )

            if lesson:
                chunks.append(
                    f"Lesson: {lesson}"
                )

    return chunks


def read_memories() -> list[str]:
    if not MEMORY_DATABASE_FILE.exists():
        return []

    chunks: list[str] = []

    connection = sqlite3.connect(
        MEMORY_DATABASE_FILE
    )

    try:
        rows = connection.execute(
            """
            SELECT memory_type, subject, content
            FROM memories
            WHERE active = 1
            ORDER BY importance DESC, updated_at DESC
            """
        ).fetchall()

        for memory_type, subject, content in rows:
            chunks.append(
                f"Memory type: {memory_type}\n"
                f"Subject: {subject}\n"
                f"Knowledge: {content}"
            )

    finally:
        connection.close()

    return chunks


def _split_chunks(
    chunks: list[str],
    validation_fraction: float,
) -> tuple[list[str], list[str]]:
    """Deterministically set aside a fraction of chunks for validation.

    Selection is keyed by each chunk's SHA-256 content hash rather than
    list position or Python's randomized string hash, so:

    - the same corpus content always produces the same split, on any
      machine, across runs (needed to compare training runs
      objectively over time);
    - chunks from every source (base dialogue, raw text, conversations,
      corrections, memories) get a fair chance at landing in either
      split, instead of validation always being whichever source
      happens to be appended last.

    At least one chunk is always kept for training when
    ``validation_fraction`` is positive and there are at least two
    chunks; a corpus with fewer than two chunks (or a non-positive
    fraction) trains on everything and validates on nothing rather than
    raising, since "no validation split yet" is a normal state for a
    very small bootstrap corpus.
    """

    if validation_fraction <= 0.0 or len(chunks) < 2:
        return chunks, []

    indexed = list(enumerate(chunks))
    ordered_by_hash = sorted(
        indexed,
        key=lambda item: hashlib.sha256(item[1].encode("utf-8")).hexdigest(),
    )

    validation_count = min(
        max(1, round(len(chunks) * validation_fraction)),
        len(chunks) - 1,
    )

    validation_indices = {
        index for index, _ in ordered_by_hash[:validation_count]
    }

    train_chunks = [
        chunk for index, chunk in indexed if index not in validation_indices
    ]
    validation_chunks = [
        chunk for index, chunk in indexed if index in validation_indices
    ]

    return train_chunks, validation_chunks


def build_corpus() -> Path:
    chunks: list[str] = [BASE_DIALOGUE]

    chunks.extend(
        read_text_files(
            RAW_DATASET_DIRECTORY
        )
    )

    chunks.extend(
        read_text_files(
            CONVERSATION_DATASET_DIRECTORY
        )
    )

    chunks.extend(
        read_jsonl_files(
            CORRECTION_DATASET_DIRECTORY
        )
    )

    chunks.extend(
        read_memories()
    )

    cleaned_chunks = [
        chunk.strip()
        for chunk in chunks
        if chunk.strip()
    ]

    train_chunks, validation_chunks = _split_chunks(
        cleaned_chunks,
        VALIDATION_SPLIT,
    )

    # Repeat the training chunks so the model receives more training
    # windows. Validation chunks are written once, unrepeated, and are
    # never mixed into the training file - see _split_chunks.
    compiled_train = "\n\n".join(
        train_chunks * TRAIN_CHUNK_REPEAT_COUNT
    )

    compiled_validation = "\n\n".join(validation_chunks)

    COMPILED_DATASET_FILE.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    COMPILED_DATASET_FILE.write_text(
        compiled_train,
        encoding="utf-8",
    )

    COMPILED_VALIDATION_DATASET_FILE.write_text(
        compiled_validation,
        encoding="utf-8",
    )

    print(
        "Compiled corpus saved to:"
    )
    print(COMPILED_DATASET_FILE)
    print(
        f"Characters: {len(compiled_train):,}"
    )
    print(
        f"Training sections: {len(train_chunks)}"
    )
    print(
        f"Validation corpus saved to: {COMPILED_VALIDATION_DATASET_FILE}"
    )
    print(
        f"Validation sections: {len(validation_chunks)} "
        f"({len(compiled_validation):,} characters)"
    )

    return COMPILED_DATASET_FILE


if __name__ == "__main__":
    build_corpus()