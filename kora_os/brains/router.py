"""Deterministic first, then the local model - no account, no API key.

Kora's existing design is deliberately deterministic-first: a correction
Ella taught beats any model, and a hand-written greeting beats generating
one. Kora OS keeps that order and puts a single reasoning engine behind
it.

There used to be a paid stage here: Claude, reached with an
``ANTHROPIC_API_KEY``. It is gone because Kora is meant to run free and
easy - no key to obtain, no credit to run out of, nothing that stops
working when the network does. What is left is Ollama, and its failure
message names the command that fixes it rather than quietly degrading to
something else.
"""

from __future__ import annotations

from typing import Any

from kora_os.brains.base import BrainReply, TextStream, ToolStream
from kora_os.brains.local_kora import LocalKoraBrain
from kora_os.brains.ollama_brain import OllamaBrain
from kora_os.capabilities import CapabilityRegistry


class BrainRouter:
    """Answers deterministically when it can, through Ollama when it can't."""

    name = "router"

    def __init__(
        self,
        registry: CapabilityRegistry,
        memory: Any | None = None,
    ) -> None:
        self.local = LocalKoraBrain()
        self.ollama = OllamaBrain(registry, memory=memory)

    @property
    def available(self) -> bool:
        return self.local.available or self.ollama.available

    def active_brain_label(self) -> str:
        """What to show in the GUI's brain pill."""

        if self.ollama.available:
            return self.ollama.model

        return "offline"

    def status(self) -> dict[str, Any]:
        return {
            "active": self.active_brain_label(),
            "local_responders": {
                "available": self.local.available,
                "role": "corrections and greetings, instant and offline",
            },
            "ollama": {
                "available": self.ollama.available,
                "model": self.ollama.model,
                "reason": self.ollama.unavailable_reason,
                "role": "the reasoning engine: free, private, offline",
            },
        }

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

        # Stage 2: the model. If it is not running, say what to run
        # instead of pretending an answer came from somewhere.
        if not self.ollama.available:
            reason = self.ollama.unavailable_reason or "Ollama is not available."
            return BrainReply(
                text=f"I have no working reasoning engine right now.\n\n- {reason}",
                source="error",
                metadata={"attempts": [f"ollama: {reason}"]},
            )

        # OllamaBrain returns source="error" with a message that already
        # names the fix, so it is passed through rather than rewritten.
        return await self.ollama.respond(
            message, history=history, on_text=on_text, on_tool=on_tool
        )
