"""Storage relocation touches real user data, so its guard rails are tested.

The riskiest properties here are "never move a system path" and "never
junction breakable data onto a drive that disconnects" - both are cheap
to assert and expensive to get wrong.
"""

from __future__ import annotations

import asyncio
from pathlib import Path

import pytest

from kora_os.capabilities import build_registry
from kora_os.capabilities.storage import (
    BREAKS_IF_ABSENT,
    SAFE_IF_ABSENT,
    Candidate,
    _risk_for_path,
    is_protected,
    relocate_path,
)
from kora_os.permissions.gate import PermissionGate


class _SilentAudit:
    def record(self, **kwargs) -> dict:
        return kwargs


@pytest.mark.parametrize(
    "path",
    [
        "C:\\Windows",
        "C:\\Windows\\System32",
        "C:\\Program Files",
        "C:\\Program Files (x86)\\Something",
        "C:\\ProgramData\\Microsoft\\Crypto",
        "C:\\",
        "C:\\$Recycle.Bin",
        "C:\\Users\\goldie\\AppData\\Local\\Microsoft\\Windows\\History",
    ],
)
def test_system_paths_are_protected(path):
    assert is_protected(path), f"{path} must never be relocatable"


@pytest.mark.parametrize(
    "path",
    ["C:\\Users\\goldie\\Downloads", "C:\\Users\\goldie\\Videos", "D:\\Project-Kora"],
)
def test_ordinary_paths_are_not_protected(path):
    assert not is_protected(path)


def test_relocating_a_protected_path_raises():
    with pytest.raises(PermissionError):
        relocate_path("C:\\Windows\\System32")


def test_media_is_classified_safe_if_absent():
    assert _risk_for_path(Path.home() / "Videos") == SAFE_IF_ABSENT


def test_caches_are_classified_as_breaking():
    cache = Path.home() / "AppData" / "Local" / "pip" / "Cache"
    assert _risk_for_path(cache) == BREAKS_IF_ABSENT


def test_unknown_paths_default_to_the_cautious_band():
    """An unrecognised folder is assumed to be something software reads."""

    assert _risk_for_path(Path("C:/SomeRandomFolder")) == BREAKS_IF_ABSENT


def test_breakable_data_is_not_recommended_on_an_unreliable_drive():
    candidate = Candidate(
        path=Path("C:/Users/goldie/AppData/Local/pip/Cache"),
        category="package-cache",
        size_bytes=10 * 1024**3,
        is_directory=True,
        reason="pip cache",
        risk=BREAKS_IF_ABSENT,
    )

    # The drive is configured unreliable by default on this machine.
    assert not candidate.junction_safe
    assert not candidate.as_dict()["recommended"]


def test_media_is_recommended_even_on_an_unreliable_drive():
    candidate = Candidate(
        path=Path("C:/Users/goldie/Videos"),
        category="media",
        size_bytes=20 * 1024**3,
        is_directory=True,
        reason="video files",
        risk=SAFE_IF_ABSENT,
    )

    assert candidate.junction_safe


def test_every_capability_declares_a_schema_and_tier():
    """A capability without a schema would break the Claude tools array."""

    registry = build_registry(PermissionGate(audit=_SilentAudit()))

    for name in registry.names():
        capability = registry.get(name)

        assert capability is not None
        assert capability.description.strip(), f"{name} needs a description"
        assert capability.input_schema.get("type") == "object", f"{name} schema"
        assert capability.tier is not None


def test_tool_definitions_are_stable_across_calls():
    """Tool order feeds the cached prompt prefix; it must not wobble."""

    registry = build_registry(PermissionGate(audit=_SilentAudit()))

    first = [tool["name"] for tool in registry.tool_definitions()]
    second = [tool["name"] for tool in registry.tool_definitions()]

    assert first == second == sorted(first)


def test_sparse_files_report_their_real_allocation(tmp_path):
    """A sparse file's logical size is not space that can be reclaimed.

    RPCS3 leaves a 32 GB sparse scratch file in Temp on this machine with
    zero bytes actually written. Reporting st_size there would promise
    Ella 32 GB of free space that does not exist.
    """

    import subprocess

    from kora_os.capabilities.storage import allocated_size

    size = 256 * 1024**2  # 256 MB logical
    target = tmp_path / "sparse.bin"
    target.write_bytes(b"\0" * 4096)

    marked = subprocess.run(
        ["fsutil", "sparse", "setflag", str(target)],
        capture_output=True,
        text=True,
    )

    if marked.returncode != 0:
        pytest.skip("fsutil sparse unavailable on this system")

    with target.open("r+b") as handle:
        handle.truncate(size)

    # Extending a sparse-flagged file does not reliably deallocate on
    # every NTFS configuration; punching the range explicitly does.
    punched = subprocess.run(
        ["fsutil", "sparse", "setrangezero", str(target), "0", str(size)],
        capture_output=True,
        text=True,
    )

    if punched.returncode != 0:
        pytest.skip("fsutil sparse setrangezero unavailable")

    assert target.stat().st_size == size, "logical size should be unchanged"
    assert allocated_size(target) < size // 4, (
        "a sparse file's hole must not be counted as reclaimable space"
    )


def test_allocated_size_matches_stat_for_ordinary_files(tmp_path):
    from kora_os.capabilities.storage import allocated_size

    target = tmp_path / "plain.txt"
    target.write_bytes(b"x" * 5000)

    # Rounded up to a cluster, so allocation is >= logical but sane.
    assert allocated_size(target) >= 5000
    assert allocated_size(target) < 100_000


def test_controlling_an_unpaired_device_is_refused():
    from kora_os.capabilities.devices import control_light

    with pytest.raises(PermissionError):
        control_light(device="a light that was never paired", power=True)
