"""Cleans up raw model output without masking severe generation failure.

Purpose
-------
The tiny local model occasionally produces text that is *mostly* fine
but has minor artifacts: doubled words ("directly, directly"),
duplicate adjacent sentences, stray whitespace, or a truncated final
fragment. This module fixes those cosmetic issues. It deliberately
does **not** try to repair text that is fundamentally broken (that is
what ``ChatEngine``'s validation/safe-fallback path is for) - if the
input is severe garbage, sanitizing it further would just produce
polished-looking nonsense.

Responsibilities
-----------------
- Collapse repeated whitespace.
- Limit immediate word repetition ("directly, directly, directly" ->
  "directly").
- Remove duplicate adjacent sentences.
- Remove an incomplete trailing fragment (a final "sentence" with no
  terminal punctuation that is short enough to look like a cutoff).
- Cap total output length.

Inputs
------
A raw response string from the model.

Outputs
-------
A cleaned string, safe to show to Ella.

Dependencies
------------
The standard library only (``re``).

Failure Modes
--------------
None; on any unexpected input this degrades to returning the
whitespace-collapsed original text rather than raising.

Future Expansion
-----------------
- Locale-aware sentence splitting.
"""

from __future__ import annotations

import re

_WHITESPACE_PATTERN = re.compile(r"\s+")
_SENTENCE_SPLIT_PATTERN = re.compile(r"(?<=[.!?])\s+")
_MAX_RESPONSE_LENGTH = 600


def _collapse_whitespace(text: str) -> str:
    return _WHITESPACE_PATTERN.sub(" ", text).strip()


def _limit_repeated_words(text: str) -> str:
    """Collapse runs of the same word (ignoring case/punctuation) to one."""

    tokens = text.split(" ")
    cleaned: list[str] = []

    for token in tokens:
        bare = re.sub(r"[^\w]", "", token).lower()

        if (
            cleaned
            and bare
            and bare == re.sub(r"[^\w]", "", cleaned[-1]).lower()
        ):
            continue

        cleaned.append(token)

    return " ".join(cleaned)


def _remove_duplicate_adjacent_sentences(text: str) -> str:
    sentences = _SENTENCE_SPLIT_PATTERN.split(text)
    cleaned: list[str] = []

    for sentence in sentences:
        normalized = sentence.strip().lower()

        if cleaned and normalized == cleaned[-1].strip().lower():
            continue

        cleaned.append(sentence)

    return " ".join(part for part in cleaned if part)


def _remove_incomplete_trailing_fragment(text: str) -> str:
    if not text:
        return text

    if text[-1] in ".!?\"'":
        return text

    sentences = _SENTENCE_SPLIT_PATTERN.split(text)

    if len(sentences) <= 1:
        return text

    last = sentences[-1].strip()

    # A short, unterminated final fragment looks like a cutoff; drop it
    # rather than show Ella half a thought. Longer trailing text is
    # left alone since it may simply be a valid final sentence that is
    # missing punctuation.
    if len(last) < 40:
        return " ".join(sentences[:-1]).strip()

    return text


def sanitize_response(text: str, max_length: int = _MAX_RESPONSE_LENGTH) -> str:
    """Clean up cosmetic issues in a model response, preserving valid text."""

    cleaned = _collapse_whitespace(text)
    cleaned = _limit_repeated_words(cleaned)
    cleaned = _remove_duplicate_adjacent_sentences(cleaned)
    cleaned = _remove_incomplete_trailing_fragment(cleaned)
    cleaned = _collapse_whitespace(cleaned)

    if len(cleaned) > max_length:
        cleaned = cleaned[:max_length].rstrip()

    return cleaned
