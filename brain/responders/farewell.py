"""Deterministic farewell responses (FAREWELL intent)."""

from __future__ import annotations

from personality.profile import Personality


def respond_farewell(personality: Personality) -> str:
    """Return a short goodbye."""

    return f"Catch you later, {personality.user_name}. I'll be here."
