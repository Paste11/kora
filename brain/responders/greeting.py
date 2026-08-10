"""Deterministic greeting responses (GREETING and GOOD_MORNING intents)."""

from __future__ import annotations

from personality.profile import Personality


def respond_greeting(personality: Personality) -> str:
    """Return a concise, upbeat greeting using Ella's name."""

    return f"Hey {personality.user_name}! Kora here, ready when you are."


def respond_good_morning(personality: Personality) -> str:
    """Return a concise morning greeting."""

    return f"Good morning, {personality.user_name}! Let's make it a good one."
