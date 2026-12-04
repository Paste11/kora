"""The permission gate is the load-bearing safety property of Kora OS.

These tests use ``asyncio.run`` inside sync tests rather than pulling in
pytest-asyncio, so the existing suite runs unchanged.
"""

from __future__ import annotations

import asyncio

from kora_os.capabilities.registry import Capability, CapabilityRegistry
from kora_os.permissions.gate import PermissionGate, Tier, classify_arguments


class _SilentAudit:
    """Captures audit entries instead of writing to the real log file."""

    def __init__(self) -> None:
        self.entries: list[dict] = []

    def record(self, **kwargs) -> dict:
        self.entries.append(kwargs)
        return kwargs


def _gate(confirm=None, autonomy: str = "guarded") -> PermissionGate:
    """A gate with autonomy pinned.

    Defaults to "guarded" so these tests exercise the gating mechanism
    itself rather than whatever the shipped default happens to be. The
    autonomy levels get their own tests below.
    """

    return PermissionGate(audit=_SilentAudit(), confirm=confirm, autonomy=autonomy)


def test_auto_tier_runs_without_asking():
    asked = False

    async def confirm(_request):
        nonlocal asked
        asked = True
        return True

    gate = _gate(confirm)
    decision = asyncio.run(gate.evaluate("read_file", Tier.AUTO, "read a file", {}))

    assert decision.allowed
    assert not asked


def test_confirm_tier_waits_for_approval():
    gate = _gate(lambda request: _resolve(True))
    decision = asyncio.run(gate.evaluate("write_file", Tier.CONFIRM, "write", {}))

    assert decision.allowed
    assert decision.asked_user


def test_confirm_tier_respects_a_decline():
    gate = _gate(lambda request: _resolve(False))
    decision = asyncio.run(gate.evaluate("run_command", Tier.CONFIRM, "run", {}))

    assert not decision.allowed
    assert decision.asked_user


def test_confirm_fails_closed_with_no_approver():
    """A missing approval channel must deny, never silently allow."""

    gate = _gate(confirm=None)
    decision = asyncio.run(gate.evaluate("write_file", Tier.CONFIRM, "write", {}))

    assert not decision.allowed
    assert not decision.asked_user


def test_never_tier_is_refused_even_with_an_approver():
    approvals = 0

    async def confirm(_request):
        nonlocal approvals
        approvals += 1
        return True

    gate = _gate(confirm)
    decision = asyncio.run(gate.evaluate("read_file", Tier.NEVER, "read", {}))

    assert not decision.allowed
    assert approvals == 0, "NEVER must not even offer an approval prompt"


def test_private_keys_escalate_to_never():
    tier, label = classify_arguments({"path": "C:/Users/example/.ssh/id_rsa"})

    assert tier is Tier.NEVER
    assert "SSH" in label


def test_browser_password_store_escalates_to_never():
    tier, _label = classify_arguments(
        {"path": "C:/Users/example/AppData/Local/Google/Chrome/User Data/Default/Login Data"}
    )

    assert tier is Tier.NEVER


def test_env_file_escalates_to_confirm_not_never():
    """Developers legitimately read .env files - ask rather than refuse."""

    tier, _label = classify_arguments({"path": "D:/Project-Kora/.env"})

    assert tier is Tier.CONFIRM


def test_ordinary_paths_do_not_escalate():
    tier, _label = classify_arguments({"path": "D:/Project-Kora/README.md"})

    assert tier is Tier.AUTO


def test_escalation_applies_to_an_auto_capability():
    """read_file is AUTO, but reading a private key must still be refused."""

    gate = _gate(lambda request: _resolve(True))

    decision = asyncio.run(
        gate.evaluate(
            "read_file",
            Tier.AUTO,
            "read a file",
            {"path": "C:/Users/example/.ssh/id_ed25519"},
        )
    )

    assert not decision.allowed
    assert decision.tier is Tier.NEVER


def test_gate_never_lowers_a_declared_tier():
    gate = _gate()
    tier, _ = gate.resolve_tier(Tier.CONFIRM, {"path": "D:/harmless.txt"})

    assert tier is Tier.CONFIRM


def test_registry_refuses_to_run_a_denied_capability():
    ran = False

    def handler(**_kwargs):
        nonlocal ran
        ran = True
        return "should not happen"

    gate = _gate(lambda request: _resolve(False))
    registry = CapabilityRegistry(gate)

    registry.register(
        Capability(
            name="dangerous",
            description="test",
            tier=Tier.CONFIRM,
            input_schema={"type": "object", "properties": {}},
            handler=handler,
        )
    )

    result = asyncio.run(registry.invoke("dangerous", {}))

    assert not result.ok
    assert not ran, "handler must not execute when the gate denies"


def test_registry_runs_an_approved_capability():
    gate = _gate(lambda request: _resolve(True))
    registry = CapabilityRegistry(gate)

    registry.register(
        Capability(
            name="safe",
            description="test",
            tier=Tier.AUTO,
            input_schema={"type": "object", "properties": {}},
            handler=lambda: {"value": 42},
        )
    )

    result = asyncio.run(registry.invoke("safe", {}))

    assert result.ok
    assert result.content == {"value": 42}


def test_unknown_capability_is_an_error_not_a_crash():
    registry = CapabilityRegistry(_gate())
    result = asyncio.run(registry.invoke("does_not_exist", {}))

    assert not result.ok
    assert "No such capability" in (result.error or "")


async def _resolve(value: bool) -> bool:
    return value


# --- Autonomy levels -------------------------------------------------


def test_guarded_keeps_every_action_gated():
    gate = _gate(autonomy="guarded")

    assert gate.apply_autonomy("write_file", Tier.CONFIRM) is Tier.CONFIRM
    assert gate.apply_autonomy("delete_path", Tier.CONFIRM) is Tier.CONFIRM
    assert gate.apply_autonomy("run_command", Tier.CONFIRM) is Tier.CONFIRM


def test_trusted_releases_reversible_actions():
    """Writes back up, deletes quarantine, relocations undo - so they run."""

    gate = _gate(autonomy="trusted")

    for capability in (
        "write_file",
        "delete_path",
        "relocate_to_storage_drive",
        "archive_stale_files",
        "pair_device",
    ):
        assert gate.apply_autonomy(capability, Tier.CONFIRM) is Tier.AUTO, capability


def test_trusted_still_gates_arbitrary_shell():
    """A shell string is unbounded and permanent - it keeps asking."""

    gate = _gate(autonomy="trusted")

    assert gate.apply_autonomy("run_command", Tier.CONFIRM) is Tier.CONFIRM


def test_full_releases_shell_too():
    gate = _gate(autonomy="full")

    assert gate.apply_autonomy("run_command", Tier.CONFIRM) is Tier.AUTO


def test_autonomy_never_unlocks_credential_stores():
    """The one guard that no autonomy level may relax.

    It protects Ella from the model's mistakes, not from her own choices,
    so granting the model more freedom must not widen it.
    """

    for level in ("guarded", "trusted", "full"):
        gate = _gate(lambda request: _resolve(True), autonomy=level)

        decision = asyncio.run(
            gate.evaluate(
                "write_file",
                Tier.CONFIRM,
                "write a file",
                {"path": "C:/Users/example/.ssh/id_rsa"},
            )
        )

        assert not decision.allowed, f"{level} must not permit credential access"
        assert decision.tier is Tier.NEVER


def test_autonomy_never_raises_an_auto_capability():
    """Autonomy only ever relaxes - it cannot make a read start asking."""

    for level in ("guarded", "trusted", "full"):
        gate = _gate(autonomy=level)

        assert gate.apply_autonomy("read_file", Tier.AUTO) is Tier.AUTO
        assert gate.apply_autonomy("read_file", Tier.NEVER) is Tier.NEVER


def test_unclassified_capability_keeps_asking_under_trusted():
    """A new power must be classified deliberately, not inherit freedom."""

    gate = _gate(autonomy="trusted")

    assert gate.apply_autonomy("some_future_capability", Tier.CONFIRM) is Tier.CONFIRM


def test_trusted_write_runs_without_an_approver():
    """End to end: under trusted, a write proceeds with no GUI attached."""

    ran = {"value": False}

    def handler(**_kwargs):
        ran["value"] = True
        return "written"

    registry = CapabilityRegistry(_gate(autonomy="trusted"))
    registry.register(
        Capability(
            name="write_file",
            description="test",
            tier=Tier.CONFIRM,
            input_schema={"type": "object", "properties": {}},
            handler=handler,
        )
    )

    result = asyncio.run(registry.invoke("write_file", {}))

    assert result.ok
    assert ran["value"]
    assert not result.asked_user
