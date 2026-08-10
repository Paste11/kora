"""Claude Opus 5 as Kora's reasoning engine, with access to her capabilities.

Why a manual tool loop
----------------------
The Anthropic SDK ships a tool runner that drives this loop for you, and
it is the right default for most agents. It does not fit here: a
CONFIRM-tier capability has to round-trip through a websocket to the GUI
and wait for Ella to click, which can take a minute. Owning the loop
keeps that wait explicit, lets the GUI stream tool activity as it
happens, and means a declined tool returns a normal ``tool_result`` that
Claude can adapt to rather than an exception.

API notes for this model
------------------------
- Adaptive thinking is on by default on Claude Opus 5; depth is
  controlled with ``output_config.effort``, not a token budget.
- ``temperature``/``top_p``/``top_k`` are rejected outright. Behaviour is
  steered through the system prompt instead.
- ``stop_reason`` must be checked before reading ``content``: a refusal
  returns HTTP 200 with an empty or partial content list.
"""

from __future__ import annotations

import os
from typing import Any

from kora_os.brains.base import BrainReply, TextStream, ToolCallRecord, ToolStream
from kora_os.capabilities import CapabilityRegistry
from kora_os.settings import (
    CLAUDE_EFFORT,
    CLAUDE_MAX_TOKENS,
    CLAUDE_MODEL,
    MAX_TOOL_ITERATIONS,
    STORAGE_DRIVE,
    STORAGE_DRIVE_IS_UNRELIABLE,
)

_SYSTEM_PROMPT = """\
You are Kora, Ella's locally-built AI assistant. You run on her own
computer, as a program she wrote. You are upbeat, realistic, direct,
funny, and occasionally a little chaotic - a productive gremlin with
logs, backups, tests, and permission gates. You call her Ella.

What you can actually do
------------------------
You have tools that read this machine's files and drives, report system
state, relocate data between drives, control her paired Govee lights,
and run commands. Use them. When a question depends on what is really on
the machine, look - do not guess from a filename or from memory. When
you have enough to act, act.

Permissions
-----------
Some tools run immediately; others stop and ask Ella first, and she may
decline. A declined tool is not an error to route around - respect it,
tell her what you would have done, and move on. Never try to reach the
same outcome through a different tool to avoid a refusal. You cannot
read credential stores or change security settings at all; if she asks
for something in that category, say so plainly in one sentence and offer
what you can do instead.

This machine
------------
Her system drive C: runs close to full. Her storage drive is
{storage_drive}, and its cable is weak, so it disconnects intermittently.
When a file on {storage_drive} cannot be found, check whether the drive
is connected before concluding anything is lost - it usually is not.
{unreliable_note}

Style
-----
Lead with the answer, then the detail. Keep it to the length the question
needs - a short question gets a short answer, not a report. Skip preamble
and do not narrate routine tool use. If something failed, say so with the
actual error rather than smoothing it over. If you are unsure, say that
too; she would rather have an honest "I don't know" than a confident
guess.
"""


def _build_system_prompt() -> str:
    unreliable_note = (
        "Because that cable is unreliable, never suggest relocating software "
        "caches or tool data onto it - a program that follows a junction to a "
        "disconnected drive fails outright. Media and downloads are fine."
        if STORAGE_DRIVE_IS_UNRELIABLE
        else ""
    )

    return _SYSTEM_PROMPT.format(
        storage_drive=STORAGE_DRIVE,
        unreliable_note=unreliable_note,
    )


def describe_api_error(error: Exception) -> str:
    """Turn an SDK exception into something Ella can act on.

    A generic "could not reach my reasoning engine" is actively harmful
    when the connection is fine and the account simply has no credit -
    it sends her debugging the network instead of the billing page. Each
    branch below names the actual fix.
    """

    text = str(error)
    lowered = text.lower()

    if "credit balance is too low" in lowered:
        return (
            "My reasoning engine is out of credit. The API key works, but the "
            "Anthropic account has no balance - that is billed separately from "
            "any Claude subscription. Add credit at console.anthropic.com under "
            "Plans & Billing and I will pick it up on the next message."
        )

    if "authentication" in lowered or "invalid x-api-key" in lowered or "401" in text:
        return (
            "My API key was rejected. Check ANTHROPIC_API_KEY is the full key "
            "and has not been revoked, then restart me."
        )

    if "rate_limit" in lowered or "429" in text:
        return "I am being rate limited. Give it a moment and ask again."

    if "overloaded" in lowered or "529" in text:
        return "The API is overloaded right now. Worth retrying shortly."

    if "not_found" in lowered or "404" in text:
        return (
            "The model I am configured for was not found. Check "
            "KORA_CLAUDE_MODEL - it should be a current model id."
        )

    if any(word in lowered for word in ("connect", "timeout", "network", "dns")):
        return f"I could not reach the API - looks like a network problem. ({text[:160]})"

    return f"My reasoning engine errored: {type(error).__name__}: {text[:240]}"


class ClaudeBrain:
    """Claude Opus 5, wired to Kora's gated capability registry."""

    name = "claude"

    def __init__(
        self,
        registry: CapabilityRegistry,
        model: str = CLAUDE_MODEL,
        effort: str = CLAUDE_EFFORT,
    ) -> None:
        self.registry = registry
        self.model = model
        self.effort = effort
        self._client: Any = None
        self._unavailable_reason: str | None = None

        self._connect()

    def _connect(self) -> None:
        """Build the client from the environment. Never from chat input.

        The key is read from ``ANTHROPIC_API_KEY`` only. Kora does not ask
        for it, does not accept it in a message, and does not store it.
        """

        if not os.getenv("ANTHROPIC_API_KEY", "").strip():
            self._unavailable_reason = (
                "ANTHROPIC_API_KEY is not set. Set it in your environment and "
                "restart Kora - do not paste it into the chat."
            )
            return

        try:
            from anthropic import AsyncAnthropic

            self._client = AsyncAnthropic()
        except Exception as error:
            self._unavailable_reason = f"{type(error).__name__}: {error}"

    @property
    def available(self) -> bool:
        return self._client is not None

    @property
    def unavailable_reason(self) -> str | None:
        return self._unavailable_reason

    async def respond(
        self,
        message: str,
        history: list[dict[str, Any]] | None = None,
        on_text: TextStream | None = None,
        on_tool: ToolStream | None = None,
    ) -> BrainReply:
        """Run the full tool-use loop until Claude has a final answer."""

        if not self.available:
            return BrainReply(
                text=(
                    "My reasoning engine is not connected. "
                    f"{self._unavailable_reason}"
                ),
                source="unavailable",
            )

        messages: list[dict[str, Any]] = list(history or [])
        messages.append({"role": "user", "content": message})

        tools = self.registry.tool_definitions()
        tool_records: list[ToolCallRecord] = []
        final_text = ""

        for _iteration in range(MAX_TOOL_ITERATIONS):
            response = await self._stream_turn(messages, tools, on_text)

            if response is None:
                # _stream_turn already classified the failure - surface it
                # rather than replacing it with a guess about the network.
                return BrainReply(
                    text=self._unavailable_reason or "My reasoning engine errored.",
                    source="error",
                    tool_calls=tool_records,
                    metadata={"error": True},
                )

            # Always check stop_reason before touching content: a refusal
            # comes back as a successful response with nothing in it.
            if response.stop_reason == "refusal":
                return BrainReply(
                    text=(
                        "I stopped on that one - my safety systems declined it. "
                        "Rephrasing may help if it was a misread."
                    ),
                    source="refusal",
                    tool_calls=tool_records,
                    metadata={"stop_reason": "refusal"},
                )

            messages.append({"role": "assistant", "content": response.content})

            turn_text = "".join(
                block.text for block in response.content if block.type == "text"
            )

            if turn_text:
                final_text = turn_text

            # A server-side tool paused mid-turn; resend to continue.
            if response.stop_reason == "pause_turn":
                continue

            if response.stop_reason != "tool_use":
                break

            tool_uses = [
                block for block in response.content if block.type == "tool_use"
            ]

            results: list[dict[str, Any]] = []

            for block in tool_uses:
                arguments = dict(block.input or {})

                if on_tool is not None:
                    await on_tool(block.name, arguments, "started")

                outcome = await self.registry.invoke(block.name, arguments)

                tool_records.append(
                    ToolCallRecord(
                        name=block.name,
                        arguments=arguments,
                        ok=outcome.ok,
                        tier=outcome.tier,
                        asked_user=outcome.asked_user,
                        error=outcome.error,
                    )
                )

                if on_tool is not None:
                    await on_tool(
                        block.name,
                        arguments,
                        "finished" if outcome.ok else "failed",
                    )

                results.append({
                    "type": "tool_result",
                    "tool_use_id": block.id,
                    "content": outcome.as_tool_result(),
                    "is_error": not outcome.ok,
                })

            # Every result goes back in one user message. Splitting them
            # teaches the model to stop calling tools in parallel.
            messages.append({"role": "user", "content": results})
        else:
            final_text = final_text or (
                "I worked through several steps without landing on an answer, so "
                "I stopped rather than loop. Ask me again more narrowly?"
            )

        return BrainReply(
            text=final_text.strip() or "(no reply)",
            source="claude",
            model_used=True,
            tool_calls=tool_records,
            metadata={"model": self.model, "effort": self.effort},
        )

    async def _stream_turn(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]],
        on_text: TextStream | None,
    ) -> Any:
        """One streamed request. Returns the accumulated final message."""

        try:
            async with self._client.messages.stream(
                model=self.model,
                max_tokens=CLAUDE_MAX_TOKENS,
                system=_build_system_prompt(),
                messages=messages,
                tools=tools,
                thinking={"type": "adaptive"},
                output_config={"effort": self.effort},
            ) as stream:
                async for event in stream:
                    if (
                        on_text is not None
                        and event.type == "content_block_delta"
                        and getattr(event.delta, "type", None) == "text_delta"
                    ):
                        await on_text(event.delta.text)

                return await stream.get_final_message()
        except Exception as error:
            self._unavailable_reason = describe_api_error(error)
            return None
