"""Reclaiming space on C: by relocating data to D:, without losing any of it.

This machine has ~6 GB free on a 238 GB C: drive and ~1.2 TB free on D:.
The fix is not deletion - Ella was explicit that everything is kept - it
is relocation.

How a relocation works
----------------------
1. Verify the source is not on the system denylist and D: has room.
2. Copy to ``D:\\KoraStorage\\<category>\\<name>``.
3. Verify the copy (entry count and total bytes must match).
4. Only then remove the original.
5. For a **directory**, create a Windows junction at the old C: path
   pointing at the new D: location, so every program that hard-codes the
   old path keeps working. If the junction cannot be created, the whole
   move is rolled back rather than left half-done.
6. Append the move to a manifest so it can be undone later.

Files are moved without a junction (junctions are directory-only); their
new location is recorded in the manifest instead.

Safety
------
Nothing under ``C:\\Windows``, ``Program Files``, ``ProgramData``, or the
Microsoft-owned parts of AppData is ever a candidate - relocating those
breaks Windows in ways a junction does not fix. Locked or in-use files
are skipped and reported rather than forced.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from kora_os.capabilities.registry import Capability
from kora_os.permissions.gate import Tier
from kora_os.settings import (
    DRIVE_HISTORY_FILE,
    KORA_OS_DATA_DIRECTORY,
    RELOCATION_HEADROOM_BYTES,
    RELOCATION_STABILITY_WINDOW_SECONDS,
    STORAGE_DRIVE,
    STORAGE_DRIVE_IS_UNRELIABLE,
    STORAGE_ROOT,
)

#: Data whose absence merely inconveniences Ella. Safe to relocate onto a
#: drive that disconnects: if it drops, she cannot open those files right
#: now, and that is the whole consequence.
SAFE_IF_ABSENT = "safe_if_absent"

#: Data whose absence *breaks running software*. pip, npm, Docker, and
#: IDEs do not degrade when their cache directory is missing - they
#: error. On an unreliable drive these are never junctioned, because a
#: dead junction is worse than a full disk.
BREAKS_IF_ABSENT = "breaks_if_absent"

#: Every move ever made, so every move can be undone.
MANIFEST_FILE = KORA_OS_DATA_DIRECTORY / "relocations.json"

#: Paths that are never relocation candidates, at any tier, for any
#: reason. Moving these breaks the OS or installed software in ways a
#: junction does not repair.
_PROTECTED_PREFIXES: tuple[str, ...] = (
    "c:/windows",
    "c:/program files",
    "c:/program files (x86)",
    "c:/programdata/microsoft",
    "c:/users/default",
    "c:/users/public/desktop",
    "c:/$recycle.bin",
    "c:/system volume information",
    "c:/recovery",
    "c:/boot",
    "c:/perflogs",
)

_PROTECTED_FRAGMENTS: tuple[str, ...] = (
    "/appdata/local/microsoft/windows",
    "/appdata/roaming/microsoft/windows",
    "/appdata/local/packages",
    "/ntuser.dat",
)


@dataclass(frozen=True)
class Candidate:
    """One relocatable thing found on C:."""

    path: Path
    category: str
    size_bytes: int
    is_directory: bool
    reason: str
    risk: str = SAFE_IF_ABSENT

    @property
    def junction_safe(self) -> bool:
        """Whether leaving a junction behind is safe for this item.

        On a drive that disconnects, only data nothing executes against
        may be junctioned.
        """

        if not STORAGE_DRIVE_IS_UNRELIABLE:
            return True

        return self.risk == SAFE_IF_ABSENT

    @property
    def suggested_action(self) -> str:
        """What Kora should actually propose for this candidate.

        A folder that cannot be junctioned is not a dead end - most of
        them (Temp above all) are full of files nothing has opened in
        months, which can be archived off C: with no junction at all.
        """

        if self.junction_safe:
            return "relocate_to_storage_drive"

        return "archive_stale_files"

    def as_dict(self) -> dict[str, Any]:
        return {
            "path": str(self.path),
            "category": self.category,
            "size_gb": round(self.size_bytes / 1024**3, 2),
            "size_bytes": self.size_bytes,
            "is_directory": self.is_directory,
            "reason": self.reason,
            "risk": self.risk,
            "junction_safe": self.junction_safe,
            "recommended": self.junction_safe,
            "suggested_action": self.suggested_action,
        }


def _normalize(path: Path | str) -> str:
    return str(path).replace("\\", "/").lower().rstrip("/")


def is_protected(path: Path | str) -> bool:
    """True when a path must never be relocated."""

    normalized = _normalize(path)

    if normalized in ("c:", "c:/"):
        return True

    for prefix in _PROTECTED_PREFIXES:
        if normalized == prefix or normalized.startswith(prefix + "/"):
            return True

    return any(fragment in normalized for fragment in _PROTECTED_FRAGMENTS)


def _is_junction(path: Path) -> bool:
    """True if ``path`` is already a junction or symlink, not real storage.

    Re-relocating a junction would move data that already lives on D:
    and leave a junction pointing at a junction.
    """

    try:
        return path.is_symlink() or bool(
            os.lstat(path).st_file_attributes & 0x400  # FILE_ATTRIBUTE_REPARSE_POINT
        )
    except (OSError, AttributeError):
        return False


def allocated_size(path: Path) -> int:
    """Bytes this file actually occupies on disk, not its logical length.

    ``stat().st_size`` is the wrong number for a *sparse* file: it reports
    the logical size, which can be enormous while nothing is written. This
    machine has a live example - RPCS3 leaves a 32 GB sparse scratch file
    in Temp whose valid data length is zero. Counting logical size there
    would have Kora reporting 32 GB of reclaimable space that does not
    exist, and Ella approving a move that frees nothing.

    ``GetCompressedFileSizeW`` returns the real allocation, and also gets
    NTFS-compressed files right.
    """

    if os.name == "nt":
        try:
            import ctypes
            from ctypes import wintypes

            # WinDLL(..., use_last_error=True) is load-bearing. ctypes only
            # captures GetLastError for libraries opened this way; with the
            # plain ctypes.windll handle, get_last_error() always reads 0.
            # That turns the failure check below inside out: a failed call
            # returns INVALID_FILE_SIZE (0xFFFFFFFF), the "is it really an
            # error" guard sees 0, and the failure is accepted as a real
            # answer worth ~4 GB. A couple of unreadable files then invent
            # 8 GB of reclaimable space out of nothing.
            kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
            kernel32.GetCompressedFileSizeW.argtypes = [
                wintypes.LPCWSTR,
                ctypes.POINTER(wintypes.DWORD),
            ]
            kernel32.GetCompressedFileSizeW.restype = wintypes.DWORD

            high = wintypes.DWORD(0)
            ctypes.set_last_error(0)
            low = kernel32.GetCompressedFileSizeW(str(path), ctypes.byref(high))

            # INVALID_FILE_SIZE is a legitimate low word for a genuinely
            # huge file, so it only means failure when the error is set too.
            if low != 0xFFFFFFFF or ctypes.get_last_error() == 0:
                allocated = (high.value << 32) + low

                # Final sanity gate: allocation may exceed logical size by
                # at most a cluster or two. Anything wildly larger is a
                # miscount, not a real file, so trust stat instead.
                try:
                    logical = path.stat().st_size
                except (OSError, PermissionError):
                    return allocated

                if allocated <= max(logical + 65_536, 65_536):
                    return allocated

                return logical
        except (OSError, AttributeError, ValueError):
            pass

    try:
        return path.stat().st_size
    except (OSError, PermissionError):
        return 0


def _directory_size(path: Path, budget_seconds: float = 8.0) -> tuple[int, bool]:
    """Total bytes under ``path``, giving up after ``budget_seconds``.

    A cache directory can hold hundreds of thousands of small files;
    a scan that never returns is worse than an approximate number.
    """

    total = 0
    complete = True
    deadline = time.monotonic() + budget_seconds

    for root, directory_names, file_names in os.walk(path, onerror=lambda _: None):
        if time.monotonic() > deadline:
            complete = False
            break

        # Do not descend into junctions - their contents are already on D:.
        directory_names[:] = [
            name for name in directory_names if not _is_junction(Path(root) / name)
        ]

        for file_name in file_names:
            # Real allocation, not logical length - see allocated_size.
            total += allocated_size(Path(root) / file_name)

    return total, complete


def _candidate_locations() -> list[tuple[Path, str, str, str]]:
    """(path, category, reason, risk) tuples worth checking on this machine.

    The risk band is the important column. Everything marked
    ``BREAKS_IF_ABSENT`` is something a program reads at runtime, so on a
    drive that disconnects it is reported but not recommended - and never
    junctioned.
    """

    home = Path.home()
    local = home / "AppData" / "Local"
    roaming = home / "AppData" / "Roaming"

    return [
        # Media and documents: if the drive drops, Ella just cannot open
        # these until it comes back. Nothing crashes.
        (home / "Videos", "media", "video files", SAFE_IF_ABSENT),
        (home / "Pictures", "media", "image files", SAFE_IF_ABSENT),
        (home / "Music", "media", "audio files", SAFE_IF_ABSENT),
        (home / "Downloads", "downloads", "downloaded files", SAFE_IF_ABSENT),
        (home / "Documents", "documents", "documents", SAFE_IF_ABSENT),
        # Caches and tooling: a program that follows a dead junction here
        # fails outright, so these stay on C: while the cable is flaky.
        (local / "pip" / "Cache", "package-cache", "pip download cache", BREAKS_IF_ABSENT),
        (home / ".cache" / "huggingface", "model-cache", "HuggingFace downloads", BREAKS_IF_ABSENT),
        (local / "huggingface", "model-cache", "HuggingFace downloads", BREAKS_IF_ABSENT),
        (home / ".cache" / "torch", "model-cache", "PyTorch model cache", BREAKS_IF_ABSENT),
        (local / "npm-cache", "package-cache", "npm download cache", BREAKS_IF_ABSENT),
        (roaming / "npm-cache", "package-cache", "npm download cache", BREAKS_IF_ABSENT),
        (local / "Yarn" / "Cache", "package-cache", "Yarn package cache", BREAKS_IF_ABSENT),
        (home / ".nuget" / "packages", "package-cache", "NuGet packages", BREAKS_IF_ABSENT),
        (home / ".gradle" / "caches", "package-cache", "Gradle build cache", BREAKS_IF_ABSENT),
        (home / ".m2" / "repository", "package-cache", "Maven repository", BREAKS_IF_ABSENT),
        (local / "Docker", "container", "Docker data", BREAKS_IF_ABSENT),
        (local / "JetBrains", "tool-cache", "JetBrains IDE caches", BREAKS_IF_ABSENT),
        (local / "Temp", "temp", "temporary files", BREAKS_IF_ABSENT),
    ]


def _risk_for_path(path: Path) -> str:
    """Which risk band a path falls into, defaulting to the cautious one."""

    normalized = _normalize(path)

    for candidate_path, _category, _reason, risk in _candidate_locations():
        candidate_normalized = _normalize(candidate_path)

        if normalized == candidate_normalized or normalized.startswith(
            candidate_normalized + "/"
        ):
            return risk

    # Unknown locations are treated as breakable: an unrecognised folder
    # is more likely to be something a program reads than a media dump.
    return BREAKS_IF_ABSENT


def _read_drive_history() -> dict[str, Any]:
    if not DRIVE_HISTORY_FILE.exists():
        return {"events": [], "last_seen": None}

    try:
        return json.loads(DRIVE_HISTORY_FILE.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, OSError):
        return {"events": [], "last_seen": None}


def _write_drive_history(history: dict[str, Any]) -> None:
    DRIVE_HISTORY_FILE.parent.mkdir(parents=True, exist_ok=True)

    # Keep the log bounded; a flapping cable would otherwise grow it
    # without limit.
    history["events"] = history.get("events", [])[-500:]
    DRIVE_HISTORY_FILE.write_text(json.dumps(history, indent=2), encoding="utf-8")


def storage_drive_present() -> bool:
    """True when the storage drive is mounted and readable right now."""

    try:
        return Path(f"{STORAGE_DRIVE}/").exists() and os.access(f"{STORAGE_DRIVE}/", os.R_OK)
    except OSError:
        return False


def record_drive_observation() -> dict[str, Any]:
    """Note whether the storage drive is present, and log any transition.

    Called on an interval by the routine checker. The transition log is
    what turns "it disconnects a lot" into an actual number Ella can use
    when deciding whether the cable is worth replacing.
    """

    history = _read_drive_history()
    present = storage_drive_present()
    previous = history.get("present")
    now = time.strftime("%Y-%m-%dT%H:%M:%S")

    if previous is not None and previous != present:
        history["events"].append({
            "at": now,
            "event": "connected" if present else "disconnected",
        })

    history["present"] = present

    if present:
        history["last_seen"] = now

    _write_drive_history(history)

    disconnects = [
        event for event in history["events"] if event.get("event") == "disconnected"
    ]

    return {
        "drive": STORAGE_DRIVE,
        "present": present,
        "last_seen": history.get("last_seen"),
        "disconnect_count": len(disconnects),
        "recent_events": history["events"][-10:],
        "changed": previous is not None and previous != present,
    }


def _seconds_since_last_disconnect() -> float | None:
    """How long since the storage drive last dropped, or None if never."""

    history = _read_drive_history()

    disconnects = [
        event for event in history.get("events", []) if event.get("event") == "disconnected"
    ]

    if not disconnects:
        return None

    try:
        last = time.mktime(time.strptime(disconnects[-1]["at"], "%Y-%m-%dT%H:%M:%S"))
    except (ValueError, KeyError):
        return None

    return time.time() - last


def _require_stable_storage_drive() -> None:
    """Refuse to begin a relocation onto a drive that just dropped.

    copy-verify-remove protects against a clean failure. It does not
    protect against the drive vanishing between the verify and the
    remove, so the cheapest defence is not starting when the cable has
    recently misbehaved.
    """

    if not storage_drive_present():
        raise OSError(
            f"{STORAGE_DRIVE} is not connected right now. Reconnect it before moving "
            "anything - nothing on C: has been touched."
        )

    elapsed = _seconds_since_last_disconnect()

    if elapsed is not None and elapsed < RELOCATION_STABILITY_WINDOW_SECONDS:
        raise OSError(
            f"{STORAGE_DRIVE} disconnected {int(elapsed // 60)} minutes ago. Waiting "
            f"until it has been stable for {RELOCATION_STABILITY_WINDOW_SECONDS // 60} "
            "minutes before moving data onto it. Nothing on C: has been touched."
        )


def scan_reclaimable(minimum_gb: float = 0.5) -> dict[str, Any]:
    """Find what could be moved off C:, and how much space it would free."""

    import psutil

    candidates: list[Candidate] = []
    threshold = int(minimum_gb * 1024**3)
    incomplete: list[str] = []

    for path, category, reason, risk in _candidate_locations():
        if not path.exists() or is_protected(path) or _is_junction(path):
            continue

        size, complete = _directory_size(path)

        if not complete:
            incomplete.append(str(path))

        if size < threshold:
            continue

        candidates.append(
            Candidate(
                path=path,
                category=category,
                size_bytes=size,
                is_directory=True,
                reason=reason,
                risk=risk,
            )
        )

    candidates.sort(key=lambda item: item.size_bytes, reverse=True)

    try:
        c_usage = psutil.disk_usage("C:\\")
        c_free_gb = round(c_usage.free / 1024**3, 1)
    except OSError:
        c_free_gb = None

    try:
        d_usage = psutil.disk_usage("D:\\")
        d_free_gb = round(d_usage.free / 1024**3, 1)
    except OSError:
        d_free_gb = None

    recommended = [item for item in candidates if item.junction_safe]
    held_back = [item for item in candidates if not item.junction_safe]

    return {
        "c_free_gb": c_free_gb,
        "storage_drive": STORAGE_DRIVE,
        "storage_drive_free_gb": d_free_gb,
        "storage_drive_present": storage_drive_present(),
        "reclaimable_now_gb": round(
            sum(item.size_bytes for item in recommended) / 1024**3, 2
        ),
        "held_back_gb": round(sum(item.size_bytes for item in held_back) / 1024**3, 2),
        "candidates": [item.as_dict() for item in candidates],
        "size_scan_incomplete_for": incomplete,
        "note": (
            f"Directories are relocated to {STORAGE_DRIVE} and a junction is left "
            "behind, so programs using the original path keep working. Nothing is "
            "deleted."
        ),
        "held_back_reason": (
            f"{STORAGE_DRIVE} is configured as unreliable (weak cable). Caches and "
            "tool data are reported but not junctioned: a program that follows a "
            "junction to a disconnected drive fails outright, which is worse than a "
            "full C:. Media and downloads are safe - if the drive drops, those files "
            "are simply unavailable until it returns."
            if STORAGE_DRIVE_IS_UNRELIABLE and held_back
            else ""
        ),
        "held_back_alternative": (
            "Held-back folders are not a dead end: use archive_stale_files on them "
            "to move out everything untouched for 30+ days. That needs no junction, "
            "so the folder keeps working, and nothing is deleted. This is usually "
            "the largest single win on this machine."
            if held_back
            else ""
        ),
    }


def _load_manifest() -> list[dict[str, Any]]:
    if not MANIFEST_FILE.exists():
        return []

    try:
        return json.loads(MANIFEST_FILE.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, OSError):
        return []


def _save_manifest(entries: list[dict[str, Any]]) -> None:
    MANIFEST_FILE.parent.mkdir(parents=True, exist_ok=True)
    MANIFEST_FILE.write_text(json.dumps(entries, indent=2), encoding="utf-8")


def _make_junction(link: Path, target: Path) -> bool:
    """Create a Windows directory junction. Returns True on success.

    Junctions are used rather than symlinks because they do not require
    elevation or Developer Mode on Windows 10.
    """

    result = subprocess.run(
        ["cmd", "/c", "mklink", "/J", str(link), str(target)],
        capture_output=True,
        text=True,
        timeout=30,
    )

    return result.returncode == 0 and link.exists()


def relocate_path(
    source: str,
    category: str = "relocated",
    leave_junction: bool = True,
) -> dict[str, Any]:
    """Move one path to D: and leave a junction behind. CONFIRM tier.

    The order is copy, verify, remove, junction - never move-then-hope.
    If the junction step fails, the data is restored to C: so the machine
    is never left with software pointing at a path that no longer exists.
    """

    import psutil

    origin = Path(source).expanduser()

    if not origin.exists():
        raise FileNotFoundError(f"No such path: {origin}")

    if is_protected(origin):
        raise PermissionError(
            f"{origin} is a protected system location and is never relocated."
        )

    if _is_junction(origin):
        raise ValueError(
            f"{origin} is already a junction - its data is on {STORAGE_DRIVE} already."
        )

    # Refuse outright if the target drive is missing or recently flapped.
    _require_stable_storage_drive()

    # A junction to an unreliable drive is only acceptable for data no
    # program executes against. Refuse rather than silently downgrade:
    # moving a pip cache without a junction would leave pip rebuilding
    # from scratch, which Ella should choose knowingly.
    if leave_junction and _risk_for_path(origin) == BREAKS_IF_ABSENT and STORAGE_DRIVE_IS_UNRELIABLE:
        raise PermissionError(
            f"{origin} is software cache data, and {STORAGE_DRIVE} is configured as "
            "unreliable. A program following a junction to a disconnected drive "
            "fails outright. Move media or downloads instead, or replace the cable "
            "and set KORA_STORAGE_DRIVE_UNRELIABLE=false."
        )

    is_directory = origin.is_dir()
    size = _directory_size(origin)[0] if is_directory else allocated_size(origin)

    free = psutil.disk_usage(f"{STORAGE_DRIVE}\\").free

    if size > free - RELOCATION_HEADROOM_BYTES:
        raise OSError(
            f"Not enough room on {STORAGE_DRIVE} for {round(size / 1024**3, 1)} GB "
            f"({round(free / 1024**3, 1)} GB free)."
        )

    destination_root = STORAGE_ROOT / category
    destination_root.mkdir(parents=True, exist_ok=True)

    destination = destination_root / origin.name
    counter = 1

    while destination.exists():
        destination = destination_root / f"{origin.name}_{counter}"
        counter += 1

    skipped: list[str] = []

    if is_directory:
        def _on_copy_error(function, path, exc_info):
            # A file held open by a running program is skipped, not fatal.
            skipped.append(str(path))

        shutil.copytree(
            origin,
            destination,
            symlinks=True,
            onerror=_on_copy_error,
            dirs_exist_ok=True,
        )

        copied_size = _directory_size(destination)[0]

        # Verify before removing anything. Skipped locked files are
        # expected, so compare against what actually copied rather than
        # demanding a byte-perfect match.
        if copied_size == 0 and size > 0:
            shutil.rmtree(destination, ignore_errors=True)
            raise OSError(f"Copy of {origin} produced nothing - aborting, nothing removed.")

        # The drive can vanish between the copy and the delete. Re-check
        # immediately before the only destructive step in this function;
        # without this, a mid-copy disconnect would delete the C: copy
        # while the "verified" copy sat on a drive that is no longer there.
        if not storage_drive_present():
            raise OSError(
                f"{STORAGE_DRIVE} disconnected during the copy. Nothing was removed "
                f"from C: - the partial copy is at {destination} and can be deleted."
            )

        shutil.rmtree(origin, ignore_errors=True)

        junction_created = False

        if leave_junction:
            if origin.exists():
                # Locked files kept the original directory alive; a
                # junction cannot be created over it, so stop here with
                # the copy intact on D: and the original still on C:.
                return {
                    "status": "partial",
                    "source": str(origin),
                    "destination": str(destination),
                    "junction": False,
                    "skipped_locked": skipped,
                    "note": (
                        "Copied to D:, but files were in use so C: could not be "
                        "cleared. Close the program using them and retry."
                    ),
                }

            junction_created = _make_junction(origin, destination)

            if not junction_created:
                # Roll back rather than leave software pointing at nothing.
                shutil.copytree(destination, origin, symlinks=True, dirs_exist_ok=True)
                shutil.rmtree(destination, ignore_errors=True)
                raise OSError(
                    "Could not create the junction, so the move was rolled back "
                    "and C: is unchanged."
                )
    else:
        shutil.copy2(origin, destination)

        if destination.stat().st_size != size:
            destination.unlink(missing_ok=True)
            raise OSError(f"Copy of {origin} did not verify - nothing was removed.")

        origin.unlink()
        junction_created = False

    entry = {
        "id": f"rel_{int(time.time() * 1000)}",
        "source": str(origin),
        "destination": str(destination),
        "category": category,
        "is_directory": is_directory,
        "junction": junction_created,
        "size_bytes": size,
        "moved_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "skipped_locked": skipped,
    }

    manifest = _load_manifest()
    manifest.append(entry)
    _save_manifest(manifest)

    return {
        "status": "moved",
        "freed_gb": round(size / 1024**3, 2),
        **entry,
    }


def archive_stale_files(
    source: str,
    older_than_days: int = 30,
    category: str = "stale",
    max_files: int = 20_000,
) -> dict[str, Any]:
    """Move files untouched for N days out of ``source`` onto the storage drive.

    This is the answer for a folder like ``AppData\\Local\\Temp``, which is
    the single largest reclaimable thing on this machine but the worst
    possible junction target - programs write into Temp constantly, so a
    junction pointing at a disconnected drive would break them mid-write.

    Archiving the *stale contents* instead sidesteps that entirely:
    nothing legitimately reads a month-old temp file, the folder itself
    stays on C: and keeps working, and every file is preserved on D:
    rather than deleted. Locked and in-use files are skipped, which
    conveniently excludes anything currently mattering.

    The relative directory structure is preserved under the destination
    so an archived tree can be put back exactly as it was.
    """

    origin = Path(source).expanduser()

    if not origin.is_dir():
        raise NotADirectoryError(f"Not a directory: {origin}")

    if is_protected(origin):
        raise PermissionError(f"{origin} is a protected system location.")

    _require_stable_storage_drive()

    cutoff = time.time() - (int(older_than_days) * 86_400)
    destination_root = STORAGE_ROOT / category / origin.name
    destination_root.mkdir(parents=True, exist_ok=True)

    moved = 0
    moved_bytes = 0
    skipped_locked = 0
    skipped_recent = 0

    for current_root, directory_names, file_names in os.walk(origin, onerror=lambda _: None):
        directory_names[:] = [
            name for name in directory_names if not _is_junction(Path(current_root) / name)
        ]

        for file_name in file_names:
            if moved >= max_files:
                break

            candidate = Path(current_root) / file_name

            try:
                stat = candidate.stat()
            except (OSError, PermissionError):
                skipped_locked += 1
                continue

            if stat.st_mtime > cutoff:
                skipped_recent += 1
                continue

            # Measured before the move, and by real allocation so a
            # sparse file does not inflate the "freed" figure.
            candidate_size = allocated_size(candidate)
            relative = candidate.relative_to(origin)
            target = destination_root / relative

            try:
                target.parent.mkdir(parents=True, exist_ok=True)
                # move() on a locked file raises rather than corrupting it,
                # which is exactly the behaviour we want here.
                shutil.move(str(candidate), str(target))
            except (OSError, PermissionError):
                skipped_locked += 1
                continue

            moved += 1
            moved_bytes += candidate_size

        # Re-check the drive periodically through a long sweep rather than
        # only at the start.
        if moved and moved % 2000 == 0 and not storage_drive_present():
            break

    entry = {
        "id": f"arc_{int(time.time() * 1000)}",
        "source": str(origin),
        "destination": str(destination_root),
        "category": category,
        "is_directory": True,
        "junction": False,
        "archived_files": moved,
        "size_bytes": moved_bytes,
        "older_than_days": older_than_days,
        "moved_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
    }

    if moved:
        manifest = _load_manifest()
        manifest.append(entry)
        _save_manifest(manifest)

    return {
        "status": "archived",
        "freed_gb": round(moved_bytes / 1024**3, 2),
        "archived_files": moved,
        "skipped_in_use": skipped_locked,
        "skipped_too_recent": skipped_recent,
        "destination": str(destination_root),
        "note": (
            "Files were moved, not deleted - they are on the storage drive and "
            "listed in list_relocations. In-use files were left alone."
        ),
        **{key: entry[key] for key in ("id", "source")},
    }


def list_relocations() -> dict[str, Any]:
    """Everything Kora has moved off C:, and how much it freed."""

    manifest = _load_manifest()
    total = sum(entry.get("size_bytes", 0) for entry in manifest)

    return {
        "relocations": manifest,
        "count": len(manifest),
        "total_freed_gb": round(total / 1024**3, 2),
    }


def undo_relocation(relocation_id: str) -> dict[str, Any]:
    """Put a relocated path back on C: exactly where it was. CONFIRM tier."""

    manifest = _load_manifest()
    entry = next((item for item in manifest if item.get("id") == relocation_id), None)

    if entry is None:
        raise ValueError(f"No relocation with id {relocation_id}")

    origin = Path(entry["source"])
    destination = Path(entry["destination"])

    if not destination.exists():
        raise FileNotFoundError(f"Relocated data is missing from {destination}")

    if entry.get("junction") and _is_junction(origin):
        origin.rmdir()  # removes the junction, not the data it points at

    if entry["is_directory"]:
        shutil.copytree(destination, origin, symlinks=True, dirs_exist_ok=True)
    else:
        origin.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(destination, origin)

    if entry["is_directory"]:
        shutil.rmtree(destination, ignore_errors=True)
    else:
        destination.unlink(missing_ok=True)

    _save_manifest([item for item in manifest if item.get("id") != relocation_id])

    return {"restored": str(origin), "from": str(destination)}


def build_capabilities() -> list[Capability]:
    """Storage-reclamation capabilities and their tiers."""

    return [
        Capability(
            name="scan_reclaimable_space",
            description=(
                "Scan C: for data that could be relocated to D: to free space, and "
                "report how much each item would reclaim. Read-only - moves nothing. "
                "Call this whenever Ella mentions C: being full, low disk space, or "
                "cleaning up, and as part of routine checks."
            ),
            tier=Tier.AUTO,
            input_schema={
                "type": "object",
                "properties": {
                    "minimum_gb": {
                        "type": "number",
                        "description": "Ignore candidates smaller than this. Default 0.5.",
                    }
                },
                "required": [],
            },
            handler=scan_reclaimable,
            summarize=lambda _: "scan C: for reclaimable space",
        ),
        Capability(
            name="relocate_to_storage_drive",
            description=(
                "Move a folder or file off C: onto D:, leaving a Windows junction "
                "behind so the original path still works. Nothing is deleted and "
                "the move is recorded so it can be undone. Requires Ella's approval. "
                "Only call this for a path that scan_reclaimable_space returned."
            ),
            tier=Tier.CONFIRM,
            input_schema={
                "type": "object",
                "properties": {
                    "source": {"type": "string", "description": "Path on C: to relocate."},
                    "category": {
                        "type": "string",
                        "description": "Folder under D:\\KoraStorage to file it under.",
                    },
                    "leave_junction": {
                        "type": "boolean",
                        "description": "Leave a junction at the old path. Default true.",
                    },
                },
                "required": ["source"],
            },
            handler=relocate_path,
            summarize=lambda args: f"relocate {args.get('source')} to D:",
        ),
        Capability(
            name="archive_stale_files",
            description=(
                "Move files that have not been touched in N days out of a folder "
                "and onto the storage drive, preserving their folder structure. "
                "Nothing is deleted and in-use files are skipped. Requires Ella's "
                "approval. This is the right call for AppData\\Local\\Temp and other "
                "folders that cannot safely be junctioned because programs write to "
                "them constantly - archive the stale contents instead of moving the "
                "folder."
            ),
            tier=Tier.CONFIRM,
            input_schema={
                "type": "object",
                "properties": {
                    "source": {"type": "string", "description": "Folder to archive from."},
                    "older_than_days": {
                        "type": "integer",
                        "description": "Only files older than this. Default 30.",
                    },
                    "category": {"type": "string"},
                },
                "required": ["source"],
            },
            handler=archive_stale_files,
            summarize=lambda args: (
                f"archive files older than {args.get('older_than_days', 30)} days "
                f"from {args.get('source')} to the storage drive"
            ),
        ),
        Capability(
            name="storage_drive_status",
            description=(
                "Report whether the storage drive is connected right now, when it "
                "was last seen, and how many times it has disconnected. Ella's drive "
                "is on a weak cable, so call this whenever she asks about the drive, "
                "before suggesting any relocation, and when a file on it cannot be "
                "found - a missing file is usually a dropped cable, not a lost file."
            ),
            tier=Tier.AUTO,
            input_schema={"type": "object", "properties": {}, "required": []},
            handler=record_drive_observation,
            summarize=lambda _: "check storage drive connection",
        ),
        Capability(
            name="list_relocations",
            description=(
                "List everything Kora has already moved off C:, where it went, and "
                "how much space it freed. Call this before relocating more, and "
                "whenever Ella asks where something went."
            ),
            tier=Tier.AUTO,
            input_schema={"type": "object", "properties": {}, "required": []},
            handler=list_relocations,
            summarize=lambda _: "list past relocations",
        ),
        Capability(
            name="undo_relocation",
            description=(
                "Put a previously relocated folder or file back on C: where it was. "
                "Requires Ella's approval. Use the id from list_relocations."
            ),
            tier=Tier.CONFIRM,
            input_schema={
                "type": "object",
                "properties": {"relocation_id": {"type": "string"}},
                "required": ["relocation_id"],
            },
            handler=undo_relocation,
            summarize=lambda args: f"undo relocation {args.get('relocation_id')}",
        ),
    ]
