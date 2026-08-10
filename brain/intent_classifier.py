"""Deterministic, pattern-based intent classification for chat routing.

Purpose
-------
Before Kora ever asks the tiny local model to generate anything, she
should know *what kind of thing* Ella is asking for. Greetings,
identity questions, and memory queries do not need a language model at
all - they need a fast, predictable classifier. This module owns that
first pass so ``brain.chat_router.ChatRouter`` can dispatch to
deterministic responders whenever possible.

Responsibilities
-----------------
- Normalize the input the same way corrections are normalized so
  punctuation/casing never change the result.
- Match against a small set of hand-written patterns per intent.
- Never "overclassify": anything that does not clearly match a known
  pattern is ``GENERAL_CHAT`` with low confidence, so the router can
  fall through to memory/knowledge/model stages.

Inputs
------
A single user message string.

Outputs
-------
An ``IntentResult`` with the classified intent, a confidence score,
the pattern that matched (if any), and the normalized text used for
matching.

Dependencies
------------
The standard library only (``re``).

Failure Modes
--------------
None; unmatched input simply returns ``GENERAL_CHAT`` with
``confidence=0.0``.

Future Expansion
-----------------
- Small trained intent model once there is labeled conversation data.
- Per-user custom intents.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from enum import Enum

from learning.correction_resolver import normalize_text


class Intent(str, Enum):
    """The deterministic intents the chat router can recognize."""

    GREETING = "greeting"
    GOOD_MORNING = "good_morning"
    IDENTITY = "identity"
    MEMORY_QUERY = "memory_query"
    STATUS_QUERY = "status_query"
    THANKS = "thanks"
    FAREWELL = "farewell"
    CORRECTION_REQUEST = "correction_request"
    GENERAL_CHAT = "general_chat"


@dataclass
class IntentResult:
    """The outcome of classifying a single message."""

    intent: Intent
    confidence: float
    matched_pattern: str | None
    normalized_text: str


# Ordered most-specific-first: the first pattern whose regex matches wins.
# Each pattern is anchored loosely enough to allow short trailing/leading
# words ("hey there", "thanks so much") but specific enough to avoid
# hijacking unrelated general chat.
_INTENT_PATTERNS: list[tuple[Intent, str]] = [
    (
        Intent.GOOD_MORNING,
        r"^(good\s?morning|morning)\b",
    ),
    (
        Intent.GREETING,
        r"^(hello|hi|hey|yo|sup|greetings)\b",
    ),
    (
        Intent.IDENTITY,
        r"^(who are you|what are you|what is kora|tell me about yourself|"
        r"what is project kora|introduce yourself)\b",
    ),
    (
        Intent.MEMORY_QUERY,
        r"(what do you (remember|know) about me|"
        r"do you remember (me|anything about me)|"
        r"what have i told you|what do you remember)\b",
    ),
    (
        Intent.STATUS_QUERY,
        r"^(status|how are you( doing)?|what is your status|system status)\b",
    ),
    (
        Intent.CORRECTION_REQUEST,
        r"^(correct|teach|no thats wrong|thats wrong|not right|incorrect)\b",
    ),
    (
        Intent.THANKS,
        r"^(thanks|thank you|thx|ty|appreciate it)\b",
    ),
    (
        Intent.FAREWELL,
        r"^(bye|goodbye|see you|see ya|good night|night|later|farewell)\b",
    ),
]


def classify_intent(user_message: str) -> IntentResult:
    """Classify ``user_message`` into one of the deterministic intents."""

    normalized = normalize_text(user_message)

    if not normalized:
        return IntentResult(
            intent=Intent.GENERAL_CHAT,
            confidence=0.0,
            matched_pattern=None,
            normalized_text=normalized,
        )

    for intent, pattern in _INTENT_PATTERNS:
        if re.search(pattern, normalized):
            return IntentResult(
                intent=intent,
                confidence=0.95,
                matched_pattern=pattern,
                normalized_text=normalized,
            )

    return IntentResult(
        intent=Intent.GENERAL_CHAT,
        confidence=0.0,
        matched_pattern=None,
        normalized_text=normalized,
    )
