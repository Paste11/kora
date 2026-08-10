"""Deterministic resolution of Ella's taught corrections against a message.

Purpose
-------
A correction Ella teaches with ``/correct`` or ``/teach`` must win over
model generation whenever it applies. Previously this logic lived
inline in ``ChatEngine`` as a naive word-overlap heuristic, which could
both miss obvious matches (different punctuation/casing) and
occasionally let an unrelated correction hijack a message. This module
replaces that with a single, dedicated, testable resolver.

Responsibilities
-----------------
- Normalize text (lowercase, strip punctuation, collapse whitespace)
  so "Hello!", "hello", and "  hello  " all match the same taught
  situation.
- Try an exact (pre-normalization) match first, then a normalized
  match, then a conservative fuzzy match, in that order.
- Never let a low-confidence fuzzy match win over a real difference in
  meaning: the fuzzy threshold is deliberately strict.
- When multiple corrections match, prefer the most specific (longest
  normalized situation) and break remaining ties by recency (the most
  recently taught correction wins).

Inputs
------
A user message and a list of correction records (each a ``dict`` with
at least ``situation``, ``corrected_response``, and ``created_at``, as
produced by ``learning.engine.LearningEngine.list_corrections``).

Outputs
-------
A ``CorrectionMatch`` describing whether a match was found, the
response to use, the match score, the winning correction record, the
match type, and a human-readable reason (useful for ``/debug`` mode).

Dependencies
------------
The standard library only (``re``, ``difflib``).

Failure Modes
--------------
None; this module only classifies strings and never raises for
malformed correction records (missing fields are treated as empty
strings).

Future Expansion
-----------------
- Embedding-based semantic matching once Kora has a real embedding
  model of her own.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from difflib import SequenceMatcher
from enum import Enum
from typing import Any

# Fuzzy matches below this ratio are never accepted. This is
# deliberately conservative: a wrong correction hijacking an unrelated
# message is worse than falling through to the next pipeline stage.
FUZZY_MATCH_THRESHOLD = 0.87

_PUNCTUATION_PATTERN = re.compile(r"[^\w\s]")
_WHITESPACE_PATTERN = re.compile(r"\s+")


class MatchType(str, Enum):
    """How strongly (and by what method) a correction matched the input."""

    EXACT = "exact"
    NORMALIZED_EXACT = "normalized_exact"
    FUZZY = "fuzzy"
    NONE = "none"


@dataclass
class CorrectionMatch:
    """The structured outcome of trying to resolve a message against corrections."""

    matched: bool
    response: str | None
    score: float
    correction: dict[str, Any] | None
    match_type: MatchType
    reason: str


def normalize_text(text: str) -> str:
    """Lowercase, strip punctuation, and collapse whitespace for comparison."""

    lowered = text.strip().lower()
    without_punctuation = _PUNCTUATION_PATTERN.sub("", lowered)
    collapsed = _WHITESPACE_PATTERN.sub(" ", without_punctuation).strip()
    return collapsed


class CorrectionResolver:
    """Resolves a user message against Ella's taught corrections, deterministically."""

    def __init__(self, fuzzy_threshold: float = FUZZY_MATCH_THRESHOLD) -> None:
        self.fuzzy_threshold = fuzzy_threshold

    def resolve(
        self,
        user_message: str,
        corrections: list[dict[str, Any]],
    ) -> CorrectionMatch:
        """Find the best matching correction for ``user_message``, if any."""

        if not corrections:
            return CorrectionMatch(
                matched=False,
                response=None,
                score=0.0,
                correction=None,
                match_type=MatchType.NONE,
                reason="No corrections have been taught yet.",
            )

        normalized_input = normalize_text(user_message)

        exact_candidates: list[dict[str, Any]] = []
        normalized_candidates: list[dict[str, Any]] = []
        best_fuzzy: tuple[float, dict[str, Any]] | None = None

        for correction in corrections:
            situation = str(correction.get("situation", ""))
            normalized_situation = normalize_text(situation)

            if not normalized_situation:
                continue

            if user_message.strip() == situation.strip():
                exact_candidates.append(correction)
                continue

            if normalized_input == normalized_situation:
                normalized_candidates.append(correction)
                continue

            ratio = SequenceMatcher(None, normalized_input, normalized_situation).ratio()

            if ratio >= self.fuzzy_threshold:
                if best_fuzzy is None or ratio > best_fuzzy[0]:
                    best_fuzzy = (ratio, correction)

        if exact_candidates:
            winner = self._pick_most_specific(exact_candidates)
            return self._to_match(winner, score=1.0, match_type=MatchType.EXACT)

        if normalized_candidates:
            winner = self._pick_most_specific(normalized_candidates)
            return self._to_match(winner, score=1.0, match_type=MatchType.NORMALIZED_EXACT)

        if best_fuzzy is not None:
            ratio, correction = best_fuzzy
            return self._to_match(correction, score=ratio, match_type=MatchType.FUZZY)

        return CorrectionMatch(
            matched=False,
            response=None,
            score=0.0,
            correction=None,
            match_type=MatchType.NONE,
            reason="No exact, normalized, or fuzzy match cleared the threshold.",
        )

    @staticmethod
    def _pick_most_specific(candidates: list[dict[str, Any]]) -> dict[str, Any]:
        """Among tied candidates, prefer the longest situation, then the newest."""

        def sort_key(candidate: dict[str, Any]) -> tuple[int, str]:
            situation_length = len(normalize_text(str(candidate.get("situation", ""))))
            created_at = str(candidate.get("created_at", ""))
            return (situation_length, created_at)

        return max(candidates, key=sort_key)

    @staticmethod
    def _to_match(
        correction: dict[str, Any],
        score: float,
        match_type: MatchType,
    ) -> CorrectionMatch:
        response = str(correction.get("corrected_response", "")).strip()

        if not response:
            return CorrectionMatch(
                matched=False,
                response=None,
                score=score,
                correction=correction,
                match_type=MatchType.NONE,
                reason="Matching correction had no corrected_response text.",
            )

        return CorrectionMatch(
            matched=True,
            response=response,
            score=score,
            correction=correction,
            match_type=match_type,
            reason=f"Matched via {match_type.value} (score={score:.2f}).",
        )
