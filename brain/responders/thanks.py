"""Deterministic thanks/acknowledgement responses (THANKS intent)."""

from __future__ import annotations

from personality.profile import Personality


def respond_thanks(personality: Personality) -> str:
    """Return a short, natural acknowledgement."""

    return f"Anytime, {personality.user_name}. That's what I'm here for."
