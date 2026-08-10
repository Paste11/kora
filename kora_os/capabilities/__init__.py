"""Everything Kora can do, assembled into one gated registry."""

from __future__ import annotations

from kora_os.capabilities import devices, files, storage, system, tasks, web
from kora_os.capabilities.registry import (
    Capability,
    CapabilityRegistry,
    CapabilityResult,
)
from kora_os.permissions.gate import PermissionGate


def build_registry(gate: PermissionGate) -> CapabilityRegistry:
    """Construct the full capability set behind ``gate``.

    Adding a module here is the only way to give Kora a new ability, and
    every capability must declare its permission tier to be registered -
    so a new power cannot be added without deciding how it is gated.
    """

    registry = CapabilityRegistry(gate)

    for module in (files, system, storage, devices, tasks, web):
        registry.register_all(module.build_capabilities())

    return registry


__all__ = [
    "Capability",
    "CapabilityRegistry",
    "CapabilityResult",
    "build_registry",
]
