"""Deterministic first, then whichever reasoning engine is actually working.

Kora's existing design is deliberately deterministic-first: a correction
Ella taught beats any model, and a hand-written greeting beats generating
one. Kora OS keeps that order and replaces only the weakest stage.

Two reasoning engines sit behind that:

- **Claude** - much stronger, costs money, needs internet.
- **Ollama** - free, private, offline, slower and smaller.

Preference is set with ``KORA_BRAIN_PREFERENCE`` (``claude`` or ``local``,
default ``claude``). Whichever is preferred, the router *falls back on
failure*, not merely on absence. That distinction matters: an API key with
no credit reports itself as perfectly available and then fails on every
single message. Treating "configured" as "working" would leave Kora dead
with a usable local model sitting right there.
"""

from __future__ import annotations

import os
from typing import Any

from kora_os.brains.base import BrainReply, TextStream, ToolStream
from kora_os.brains.claude_brain import ClaudeBrain
from kora_os.brains.local_kora import LocalKoraBrain
from kora_os.brains.ollama_brain import OllamaBrain
from kora_os.capabilities import CapabilityRegistry

PREFERENCE = os.getenv("KORA_BRAIN_PREFERENCE", "claude").strip().lower()


class BrainRouter:
    """Picks the strongest brain that can actually answer right now."""

    name = "router"

    def __init__(self, registry: CapabilityRegistry) -> None:
        self.local = LocalKoraBrain()
        self.claude = ClaudeBrain(registry)
        self.ollama = OllamaBrain(registry)
        self.preference = PREFERENCE

    @property
    def available(self) -> bool:
        return self.local.available or self.claude.available or self.ollama.available

    def active_brain_label(self) -> str:
        """What to show in the GUI's brain pill."""

        if self.preference == "local" and self.ollama.available:
            return self.ollama.model

        if self.claude.available:
            return self.claude.model

        if self.ollama.available:
            return self.ollama.model

        return "offline"

    def status(self) -> dict[str, Any]:
        ollama_available = self.ollama.available

        return {
            "preference": self.preference,
            "active": self.active_brain_label(),
            "local_responders": {
                "available": self.local.available,
                "role": "corrections and greetings, instant and offline",
            },
            "claude": {
                "available": self.claude.available,
                "model": self.claude.model,
                "reason": self.claude.unavailable_reason,
                "role": "strongest reasoning; needs an API key with credit",
            },
            "ollama": {
                "available": ollama_available,
                "model": self.ollama.model,
                "reason": self.ollama.unavailable_reason,
                "role": "free, private, offline; slower on this CPU",
            },
        }

    def _order(self) -> list[Any]:
        """Reasoning engines to try, best-available first."""

        if self.preference == "local":
            return [self.ollama, self.claude]

        return [self.claude, self.ollama]

    async def respond(
        self,
        message: str,
        history: list[dict[str, Any]] | None = None,
        on_text: TextStream | None = None,
        on_tool: ToolStream | None = None,
    ) -> BrainReply:
        # Stage 1: anything Ella taught, and the obvious social turns.
        # Free, instant, and works with the network down.
        local_reply = await self.local.respond(
            message, history=history, on_text=on_text, on_tool=on_tool
        )

        if local_reply is not None:
            return local_reply

        # Stage 2: reasoning, trying each engine until one actually works.
        attempts: list[str] = []
        last_error: BrainReply | None = None

        for brain in self._order():
            if not brain.available:
                reason = getattr(brain, "unavailable_reason", None)
                attempts.append(f"{brain.name}: {reason or 'unavailable'}")
                continue

            reply = await brain.respond(
                message, history=history, on_text=on_text, on_tool=on_tool
            )

            if reply.source != "error":
                return reply

            # Configured but broken - remember why, then try the next one.
            attempts.append(f"{brain.name}: {reply.text}")
            last_error = reply

        if last_error is not None and len(attempts) == 1:
            return last_error

        return BrainReply(
            text=(
                "I have no working reasoning engine right now.\n\n"
                + "\n\n".join(f"- {attempt}" for attempt in attempts)
            ),
            source="error",
            metadata={"attempts": attempts},
        )
