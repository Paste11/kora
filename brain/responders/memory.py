"""Deterministic memory-recall responses (MEMORY_QUERY intent).

Answers "what do you remember about me" style questions by pulling
memories about Ella from the memory manager, deduplicating identical
entries, and formatting a short bullet-point summary - never raw
database rows or internal IDs.
"""

from __future__ import annotations

from typing import Any

from personality.profile import Personality

_MAX_MEMORIES_IN_RESPONSE = 5


def respond_memory_query(
    personality: Personality,
    memory: Any,
) -> tuple[str, list[int]]:
    """Summarize what Kora remembers about Ella.

    Returns a tuple of (response text, memory ids used) so the caller
    (``ChatRouter``) can record which memories informed the answer.
    """

    user_name = personality.user_name
    results: list[dict[str, Any]] = []

    for query in (user_name, "Ella"):
        results.extend(memory.recall(query=query, limit=20))

    # Deduplicate by content (case/whitespace-insensitive), preserving
    # the highest-importance copy and stable ordering.
    seen_content: dict[str, dict[str, Any]] = {}

    for item in results:
        content = str(item.get("content", "")).strip()
        key = content.lower()

        if not content:
            continue

        existing = seen_content.get(key)

        if existing is None or item.get("importance", 0) > existing.get(
            "importance", 0
        ):
            seen_content[key] = item

    deduplicated = sorted(
        seen_content.values(),
        key=lambda item: item.get("importance", 0),
        reverse=True,
    )[:_MAX_MEMORIES_IN_RESPONSE]

    if not deduplicated:
        return (
            f"I don't have any memories saved about you yet, {user_name}. "
            "Tell me something and I'll remember it.",
            [],
        )

    lines = [f"- {item['content']}" for item in deduplicated]
    memory_ids = [
        int(item["id"]) for item in deduplicated if item.get("id") is not None
    ]

    response = "I remember that:\n" + "\n".join(lines)
    return response, memory_ids
