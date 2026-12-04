"""What Kora can do, and the single door every one of those things goes through.

A ``Capability`` bundles three things that are easy to let drift apart:
the JSON schema the model sees, the Python that actually runs, and the
permission tier the call is gated at. Keeping them in one object means a
new capability cannot be added without declaring how it is gated.

``CapabilityRegistry.invoke`` is the only supported way to run one. It
asks the gate first, every time.
"""

from __future__ import annotations

import asyncio
import inspect
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

from kora_os.permissions.gate import PermissionGate, Tier


@dataclass(frozen=True)
class Capability:
    """One thing Kora can do, with its schema, code, and permission tier."""

    name: str
    description: str
    tier: Tier
    input_schema: dict[str, Any]
    handler: Callable[..., Any]

    #: Turns arguments into the one-line description Ella sees on the
    #: approval card. Falls back to the capability name when absent.
    summarize: Callable[[dict[str, Any]], str] | None = None

    def summary_for(self, arguments: dict[str, Any]) -> str:
        if self.summarize is None:
            return self.name.replace("_", " ")

        try:
            return self.summarize(arguments)
        except Exception:  # a bad summary must never block the call
            return self.name.replace("_", " ")

    def as_tool(self) -> dict[str, Any]:
        """The tool definition the model is given for this capability."""

        return {
            "name": self.name,
            "description": self.description,
            "input_schema": self.input_schema,
        }


@dataclass
class CapabilityResult:
    """Normalized outcome of a capability call, safe to hand back to the model."""

    ok: bool
    content: Any
    error: str | None = None
    tier: str = Tier.AUTO.value
    asked_user: bool = False

    def as_tool_result(self) -> str:
        """Render for a ``tool_result`` block."""

        if self.ok:
            return _stringify(self.content)

        return f"Error: {self.error}"


def _stringify(value: Any) -> str:
    import json

    if isinstance(value, str):
        return value

    try:
        return json.dumps(value, indent=2, default=str)
    except (TypeError, ValueError):
        return str(value)


class CapabilityRegistry:
    """Holds every capability and enforces the gate in front of all of them."""

    def __init__(self, gate: PermissionGate) -> None:
        self.gate = gate
        self._capabilities: dict[str, Capability] = {}

    def register(self, capability: Capability) -> Capability:
        if capability.name in self._capabilities:
            raise ValueError(f"Capability '{capability.name}' is already registered.")

        self._capabilities[capability.name] = capability
        return capability

    def register_all(self, capabilities: list[Capability]) -> None:
        for capability in capabilities:
            self.register(capability)

    def get(self, name: str) -> Capability | None:
        return self._capabilities.get(name)

    def names(self) -> list[str]:
        return sorted(self._capabilities)

    def tool_definitions(self) -> list[dict[str, Any]]:
        """Every capability as a tool definition, in a stable order.

        Sorted by name deliberately: the tools array renders at the very
        front of the prompt, so a non-deterministic order would change
        the cached prefix on every request and defeat prompt caching.
        """

        return [
            self._capabilities[name].as_tool() for name in sorted(self._capabilities)
        ]

    async def invoke(
        self,
        name: str,
        arguments: dict[str, Any] | None = None,
    ) -> CapabilityResult:
        """Gate, then run, one capability call."""

        arguments = arguments or {}
        capability = self._capabilities.get(name)

        if capability is None:
            return CapabilityResult(
                ok=False,
                content=None,
                error=f"No such capability: {name}",
            )

        decision = await self.gate.evaluate(
            capability=capability.name,
            declared_tier=capability.tier,
            summary=capability.summary_for(arguments),
            arguments=arguments,
        )

        if not decision.allowed:
            return CapabilityResult(
                ok=False,
                content=None,
                error=decision.reason,
                tier=decision.tier.value,
                asked_user=decision.asked_user,
            )

        try:
            content = await self._run(capability.handler, arguments)
        except Exception as error:  # surfaced to the model so it can adapt
            return CapabilityResult(
                ok=False,
                content=None,
                error=f"{type(error).__name__}: {error}",
                tier=decision.tier.value,
                asked_user=decision.asked_user,
            )

        return CapabilityResult(
            ok=True,
            content=content,
            tier=decision.tier.value,
            asked_user=decision.asked_user,
        )

    @staticmethod
    async def _run(handler: Callable[..., Any], arguments: dict[str, Any]) -> Any:
        """Await async handlers; push blocking ones onto a worker thread.

        File walks and subprocesses would otherwise stall the event loop
        and freeze the GUI mid-call.
        """

        if inspect.iscoroutinefunction(handler):
            return await handler(**arguments)

        return await asyncio.to_thread(lambda: handler(**arguments))
