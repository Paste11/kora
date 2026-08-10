"""The interface every brain implements, so they stay swappable.

Kora's reasoning engine is meant to change: deterministic responders
today, Claude for the hard parts, and a local open-weights model later
once the hardware supports one. Everything upstream of this module
depends only on ``Brain``, so adding that third engine is a new file
here, not a rewrite of the GUI or the API.
"""

from __future__ import annotations

from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
from typing import Any, Protocol, runtime_checkable


@dataclass
class ToolCallRecord:
    """One capability Kora used while answering, for the GUI's activity feed."""

    name: str
    arguments: dict[str, Any]
    ok: bool
    tier: str
    asked_user: bool = False
    error: str | None = None


@dataclass
class BrainReply:
    """A single answer, plus enough context to explain how it was produced."""

    text: str
    source: str
    model_used: bool = False
    tool_calls: list[ToolCallRecord] = field(default_factory=list)
    metadata: dict[str, Any] = field(default_factory=dict)

    def as_dict(self) -> dict[str, Any]:
        return {
            "text": self.text,
            "source": self.source,
            "model_used": self.model_used,
            "tool_calls": [
                {
                    "name": call.name,
                    "arguments": call.arguments,
                    "ok": call.ok,
                    "tier": call.tier,
                    "asked_user": call.asked_user,
                    "error": call.error,
                }
                for call in self.tool_calls
            ],
            "metadata": self.metadata,
        }


#: Called with each chunk of text as it is generated, so the GUI can
#: render a reply while it is still being written.
TextStream = Callable[[str], Awaitable[None]]

#: Called when a capability is about to run, and again when it finishes.
ToolStream = Callable[[str, dict[str, Any], str], Awaitable[None]]


@runtime_checkable
class Brain(Protocol):
    """Anything that can turn a message into a reply."""

    name: str

    @property
    def available(self) -> bool:
        """Whether this brain can answer at all right now."""

    async def respond(
        self,
        message: str,
        history: list[dict[str, Any]] | None = None,
        on_text: TextStream | None = None,
        on_tool: ToolStream | None = None,
    ) -> BrainReply:
        """Answer ``message``, streaming progress through the callbacks."""
