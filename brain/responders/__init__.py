"""Deterministic response handlers for high-confidence chat intents.

Each module in this package answers exactly one intent from
``brain.intent_classifier.Intent`` without ever invoking the language
model. They exist so common, predictable questions (greetings,
identity, memory recall, thanks, farewells) get fast, correct, fully
testable answers instead of noisy model generations.
"""

from __future__ import annotations

from brain.responders.farewell import respond_farewell
from brain.responders.greeting import respond_good_morning, respond_greeting
from brain.responders.identity import respond_identity
from brain.responders.memory import respond_memory_query
from brain.responders.thanks import respond_thanks

__all__ = [
    "respond_farewell",
    "respond_good_morning",
    "respond_greeting",
    "respond_identity",
    "respond_memory_query",
    "respond_thanks",
]
