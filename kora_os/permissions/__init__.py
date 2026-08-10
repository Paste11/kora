"""The gate every capability call passes through.

Nothing in ``kora_os.capabilities`` is invoked directly. The registry
hands each call to ``PermissionGate.evaluate`` first, which decides
whether it runs silently, needs Ella's explicit OK, or is refused
outright - and records the outcome either way.
"""

from kora_os.permissions.gate import (
    Decision,
    PermissionDenied,
    PermissionGate,
    PermissionRequest,
    Tier,
)

__all__ = [
    "Decision",
    "PermissionDenied",
    "PermissionGate",
    "PermissionRequest",
    "Tier",
]
