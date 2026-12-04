"""A local model via Ollama - Kora's reasoning engine.

Kora has no paid brain and needs no API key: this is the whole reasoning
stage. It costs nothing, runs offline, and keeps every message on Ella's
machine.

Tool-call translation
---------------------
Kora's capabilities declare JSON-Schema tool definitions (``input_schema``).
Ollama speaks the OpenAI-style shape (``function`` / ``parameters``), so
this module converts in both directions. The capability definitions
themselves stay in one format - the adapter absorbs the difference, which
is the whole point of having a Brain interface.

A note on model choice
----------------------
Tool calling is what makes Kora useful, and it is exactly what small
models are worst at. A 3B model will chat fine and then invent capability
names or malformed arguments. That observation is why 7B-class instruct
models were the default here.

It is also why they no longer have to be. A 7B is ~4.7 GB against the
3.8 GB free on this machine; it does not fit, and loading it is what
makes the whole laptop stop responding. But the failures that justified
it are *format* failures - a misspelled name, a wrong key, a quoted
integer - and format can be enforced from outside the model instead of
being bought with parameters. ``kora_os.brains.tool_discipline`` does
that enforcement, and this module adds one more layer on top: when a
call is still malformed after correction, it is retried once with
Ollama's ``format`` set to that capability's own schema, so the sampler
physically cannot produce invalid JSON.

None of this makes a small model reason better. It makes the difference
between reasoning correctly and typing correctly stop mattering.
"""

from __future__ import annotations

import json
import os
from typing import Any

from kora_os.brains.base import BrainReply, TextStream, ToolCallRecord, ToolStream
from kora_os.brains.memory_context import format_memories
from kora_os.brains.tool_discipline import (
    CallLedger,
    constrained_schema,
    describe_capability,
    discipline_arguments,
    resolve_capability_name,
)
from kora_os.capabilities import CapabilityRegistry
from kora_os.settings import MAX_TOOL_ITERATIONS, OLLAMA_KEEP_ALIVE, STORAGE_DRIVE

OLLAMA_HOST = os.getenv("OLLAMA_HOST", "http://127.0.0.1:11434").rstrip("/")

# 3B by default: it is the largest size that reliably fits in this
# machine's free RAM, and tool-call format is enforced by
# kora_os.brains.tool_discipline rather than bought with parameters.
OLLAMA_MODEL = os.getenv("KORA_OLLAMA_MODEL", "qwen2.5:3b")

_SYSTEM_PROMPT = f"""\
You are Kora, Ella's locally-built AI assistant, running entirely on her \
own computer. You are upbeat, realistic, direct, and a little funny. You \
call her Ella.

You have tools that read her files and drives, report system state, and \
control her paired lights. When a question depends on what is actually on \
the machine, call a tool instead of guessing. Call one tool at a time and \
wait for its result.

Some tools ask Ella for permission first and she may decline. If she \
declines, accept it and say what you would have done. Never try a \
different tool to get around a refusal.

Her system drive is C: and her storage drive is {STORAGE_DRIVE}, whose \
cable is unreliable and disconnects. If a file on {STORAGE_DRIVE} seems \
missing, check whether the drive is connected before saying it is lost.

Keep answers short and lead with the answer. If you do not know, say so.\
"""


def to_ollama_tools(tools: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Convert Kora's tool definitions to Ollama's format."""

    return [
        {
            "type": "function",
            "function": {
                "name": tool["name"],
                "description": tool["description"],
                "parameters": tool["input_schema"],
            },
        }
        for tool in tools
    ]


class OllamaBrain:
    """A local model, wired to the same gated capability registry."""

    name = "ollama"

    def __init__(
        self,
        registry: CapabilityRegistry,
        model: str = OLLAMA_MODEL,
        host: str = OLLAMA_HOST,
        memory: Any | None = None,
    ) -> None:
        self.registry = registry
        self.model = model
        self.host = host
        self.memory = memory
        self._reason: str | None = None

    def _client(self) -> Any:
        import httpx

        # Generous timeout: a 7B model on this CPU can take a while to
        # produce a first token, and that is normal, not a hang.
        return httpx.AsyncClient(timeout=httpx.Timeout(300.0, connect=5.0))

    @property
    def available(self) -> bool:
        """Whether Ollama is up and a usable model is pulled.

        The name resolution matters. The configured tag may be absent
        while another tag of the same family is installed - a machine
        with the 3B pulled and ``KORA_OLLAMA_MODEL`` still saying 7B.
        Reporting "available" there and then asking Ollama for the 7B
        produces a 404 on the first real message, which is exactly the
        confident-nonsense failure this project keeps designing out. So
        the installed sibling is adopted, and ``model`` then names what
        will actually be requested and shown.
        """

        try:
            import httpx

            response = httpx.get(f"{self.host}/api/tags", timeout=2.0)
            response.raise_for_status()
            models = [m.get("name", "") for m in response.json().get("models", [])]
        except Exception as error:
            self._reason = (
                f"Ollama is not reachable at {self.host}. Install it and run "
                f"`ollama serve`. ({type(error).__name__})"
            )
            return False

        if not models:
            self._reason = f"Ollama is running but has no models. Run: ollama pull {self.model}"
            return False

        if self.model in models:
            self._reason = None
            return True

        # Same family, different tag: use the one that is actually there.
        stem = self.model.split(":")[0]
        installed = next(
            (name for name in models if name.split(":")[0] == stem),
            None,
        )

        if installed is not None:
            self.model = installed
            self._reason = None
            return True

        self._reason = (
            f"Ollama is running but '{self.model}' is not pulled. "
            f"Run: ollama pull {self.model}  (available: {', '.join(models[:5])})"
        )
        return False

    @property
    def unavailable_reason(self) -> str | None:
        return self._reason

    def system_prompt(self, message: str) -> tuple[str, list[int]]:
        """The standing prompt, plus whatever Kora remembers that fits.

        Memories go in the system message rather than as a fake user turn:
        they are background Kora has, not something Ella just said, and a
        model that treats them as the latest message will answer *them*
        instead of her question.
        """

        block, memory_ids = format_memories(message, self.memory)

        if not block:
            return _SYSTEM_PROMPT, []

        return f"{_SYSTEM_PROMPT}\n\n{block}", memory_ids

    async def unload(self) -> bool:
        """Drop the model from RAM immediately.

        Used when Kora shuts down, so closing her window actually returns
        the memory rather than leaving several GB held by Ollama until
        its timer expires.
        """

        try:
            async with self._client() as client:
                await client.post(
                    f"{self.host}/api/chat",
                    json={"model": self.model, "messages": [], "keep_alive": 0},
                )
            return True
        except Exception:
            return False

    async def _repair_arguments(
        self,
        client: Any,
        capability: Any,
        user_message: str,
        rejected: dict[str, Any],
        problem: str,
    ) -> dict[str, Any] | None:
        """Re-ask for arguments with the sampler constrained to the schema.

        This is the layer that replaces parameters with enforcement. The
        first attempt went through the model's own tool-calling head and
        came back malformed; this one hands Ollama the capability's schema
        as ``format``, which it compiles into a grammar. The model can
        still choose *wrong* values - it cannot choose an undeclared key
        or a value of the wrong type.

        Returns ``None`` on any failure. A repair that does not work must
        cost one round trip, never the turn.
        """

        try:
            response = await client.post(
                f"{self.host}/api/chat",
                json={
                    "model": self.model,
                    "messages": [
                        {
                            "role": "user",
                            "content": (
                                f"Ella asked: {user_message}\n\n"
                                f"You tried to call {capability.name} with "
                                f"{json.dumps(rejected, default=str)}, which was "
                                f"rejected: {problem}\n\n"
                                f"Expected form: {describe_capability(capability)}\n"
                                "Reply with only the corrected arguments as JSON."
                            ),
                        }
                    ],
                    "format": constrained_schema(capability.input_schema),
                    "stream": False,
                    "keep_alive": OLLAMA_KEEP_ALIVE,
                },
            )
            response.raise_for_status()
            content = (response.json().get("message", {}) or {}).get("content", "")
            parsed = json.loads(content)
        except Exception:
            return None

        return parsed if isinstance(parsed, dict) else None

    async def respond(
        self,
        message: str,
        history: list[dict[str, Any]] | None = None,
        on_text: TextStream | None = None,
        on_tool: ToolStream | None = None,
    ) -> BrainReply:
        system_content, memory_ids = self.system_prompt(message)
        messages: list[dict[str, Any]] = [{"role": "system", "content": system_content}]

        for turn in history or []:
            content = turn.get("content")

            # History may hold structured content blocks from an earlier
            # turn; flatten those to plain text rather than choking.
            if isinstance(content, list):
                content = " ".join(
                    block.get("text", "")
                    for block in content
                    if isinstance(block, dict) and block.get("type") == "text"
                )

            if content:
                messages.append({"role": turn["role"], "content": content})

        messages.append({"role": "user", "content": message})

        tools = to_ollama_tools(self.registry.tool_definitions())
        tool_records: list[ToolCallRecord] = []
        final_text = ""

        # Every correction made on the model's behalf, so the GUI can show
        # how much scaffolding a given model needed - the number that says
        # whether a smaller model is viable here.
        repairs: list[str] = []
        failed_calls = CallLedger()

        async with self._client() as client:
            for _iteration in range(MAX_TOOL_ITERATIONS):
                try:
                    response = await client.post(
                        f"{self.host}/api/chat",
                        json={
                            "model": self.model,
                            "messages": messages,
                            "tools": tools,
                            "stream": False,
                            # Release the model's RAM shortly after the
                            # reply instead of holding several GB idle
                            # for Ollama's 5-minute default.
                            "keep_alive": OLLAMA_KEEP_ALIVE,
                        },
                    )
                    response.raise_for_status()
                    payload = response.json()
                except Exception as error:
                    return BrainReply(
                        text=(
                            f"My local model errored: {type(error).__name__}. "
                            f"Check that Ollama is running and '{self.model}' is pulled."
                        ),
                        source="error",
                        tool_calls=tool_records,
                    )

                reply = payload.get("message", {}) or {}
                text = (reply.get("content") or "").strip()
                calls = reply.get("tool_calls") or []

                if text:
                    final_text = text

                    if on_text is not None and not calls:
                        await on_text(text)

                if not calls:
                    break

                messages.append(reply)

                for call in calls:
                    function = call.get("function", {}) or {}
                    requested = function.get("name", "")
                    raw_args = function.get("arguments", {})

                    # Ollama returns a dict from most models but a JSON
                    # string from some; accept either.
                    if isinstance(raw_args, str):
                        try:
                            arguments = json.loads(raw_args)
                        except json.JSONDecodeError:
                            arguments = {}
                    else:
                        arguments = dict(raw_args or {})

                    if not isinstance(arguments, dict):
                        arguments = {}

                    # Layer 1: is this even a real capability?
                    name, note = resolve_capability_name(
                        requested, self.registry.names()
                    )

                    if name is None:
                        repairs.append(f"rejected unknown tool '{requested}'")
                        messages.append({"role": "tool", "content": note or ""})
                        continue

                    if note:
                        repairs.append(note)

                    capability = self.registry.get(name)

                    # Layer 2: do the arguments fit the declared schema?
                    report = discipline_arguments(
                        arguments, capability.input_schema
                    )

                    if report.changed:
                        repairs.append(
                            f"{name}: dropped {report.dropped or '[]'}, "
                            f"coerced {report.coerced or '[]'}"
                        )

                    # Layer 3: still wrong - re-ask with the sampler
                    # constrained to this capability's schema.
                    if not report.ok:
                        rescued = await self._repair_arguments(
                            client, capability, message, arguments, report.problem_text()
                        )

                        if rescued is not None:
                            retried = discipline_arguments(
                                rescued, capability.input_schema
                            )

                            if retried.ok:
                                repairs.append(f"{name}: arguments rebuilt under schema")
                                report = retried

                    if not report.ok:
                        repairs.append(f"{name}: unrecoverable ({report.problem_text()})")
                        messages.append({
                            "role": "tool",
                            "content": (
                                f"That call was not valid: {report.problem_text()}. "
                                f"The correct form is {describe_capability(capability)}."
                            ),
                        })
                        continue

                    arguments = report.arguments

                    # Layer 4: refuse to re-run a call that already failed
                    # this turn. Repeating one mistake until the iteration
                    # cap expires is how a small model turns a recoverable
                    # error into no answer at all.
                    if failed_calls.is_repeat(name, arguments):
                        repairs.append(f"{name}: blocked repeat of a failed call")
                        messages.append({
                            "role": "tool",
                            "content": (
                                f"You already tried {name} with exactly these "
                                "arguments and it failed. Try different arguments "
                                "or tell Ella what is blocking you."
                            ),
                        })
                        continue

                    if on_tool is not None:
                        await on_tool(name, arguments, "started")

                    outcome = await self.registry.invoke(name, arguments)

                    if not outcome.ok:
                        failed_calls.record(name, arguments)

                    tool_records.append(
                        ToolCallRecord(
                            name=name,
                            arguments=arguments,
                            ok=outcome.ok,
                            tier=outcome.tier,
                            asked_user=outcome.asked_user,
                            error=outcome.error,
                        )
                    )

                    if on_tool is not None:
                        await on_tool(
                            name, arguments, "finished" if outcome.ok else "failed"
                        )

                    messages.append({
                        "role": "tool",
                        "content": outcome.as_tool_result()[:8000],
                    })

        if on_text is not None and final_text:
            await on_text(final_text)

        metadata: dict[str, Any] = {
            "model": self.model,
            "host": self.host,
            # How much correction this model needed. An empty list
            # means it called tools cleanly on its own; a long one is
            # the evidence for moving up a size.
            "repairs": repairs,
        }

        if memory_ids:
            # Which memories went into the prompt: a wrong answer about a
            # saved fact can then be blamed on the memory or the model
            # instead of being a mystery.
            metadata["memories"] = memory_ids

        return BrainReply(
            text=final_text or "(no reply from the local model)",
            source="ollama",
            model_used=True,
            tool_calls=tool_records,
            metadata=metadata,
        )
