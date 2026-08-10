"""Deterministic identity responses (IDENTITY intent).

Prefers a description stored in the knowledge graph (so Ella can teach
Kora new facts about herself over time) and falls back to a stable,
hand-written description otherwise.
"""

from __future__ import annotations

from typing import Any

from personality.profile import Personality

_FALLBACK_IDENTITY = (
    "I'm Kora - your local AI operating system, {user_name}. I'm not a "
    "wrapper around a cloud model; I run entirely on your machine, and "
    "I learn from what you teach me, remember what matters to you, and "
    "grow alongside Project Kora."
)


def respond_identity(
    personality: Personality,
    knowledge: Any | None = None,
) -> str:
    """Answer "who/what are you" style questions deterministically."""

    if knowledge is not None:
        try:
            entities = knowledge.search(query="Kora", entity_type="person")

            if not entities:
                entities = knowledge.search(query="Kora")

        except Exception:
            entities = []

        for entity in entities:
            if entity.get("name", "").strip().lower() == "kora" and entity.get(
                "description"
            ):
                return str(entity["description"]).strip()

    return _FALLBACK_IDENTITY.format(user_name=personality.user_name)
