"""Reading, searching, and (with approval) changing files on any drive.

Reads are unrestricted by design - Ella chose "read freely" - but not
unbounded: a 4 GB log would blow both the context window and the
websocket frame, so every read and listing is capped by the limits in
``kora_os.settings``. Credential stores are handled one layer up, by
``kora_os.permissions.gate``, which escalates or refuses those paths
before the code here ever runs.
"""

from __future__ import annotations

import fnmatch
import os
import shutil
from pathlib import Path
from typing import Any

from kora_os.capabilities.registry import Capability
from kora_os.permissions.gate import Tier
from kora_os.settings import (
    MAX_DIRECTORY_ENTRIES,
    MAX_READ_BYTES,
    MAX_SEARCH_RESULTS,
)

# Directories that are always skipped when walking. They are enormous,
# change constantly, and contain nothing Ella would ask about by name.
_SKIP_DIRECTORIES = {
    "$recycle.bin",
    ".git",
    "__pycache__",
    "node_modules",
    "system volume information",
    ".venv",
    "venv",
    "windows\\winsxs",
}

_TEXT_SUFFIXES = {
    ".txt", ".md", ".py", ".js", ".ts", ".json", ".yaml", ".yml", ".toml",
    ".ini", ".cfg", ".csv", ".tsv", ".log", ".html", ".css", ".xml", ".sql",
    ".sh", ".bat", ".ps1", ".rst", ".jsonl", ".env", ".gitignore", ".c",
    ".h", ".cpp", ".java", ".rb", ".go", ".rs", ".php", ".lua", ".r",
}


def _skipped(name: str) -> bool:
    return name.lower() in _SKIP_DIRECTORIES


def list_drives() -> dict[str, Any]:
    """Every mounted drive, including anything plugged in after startup."""

    import psutil

    drives: list[dict[str, Any]] = []

    for partition in psutil.disk_partitions(all=False):
        entry: dict[str, Any] = {
            "device": partition.device,
            "mountpoint": partition.mountpoint,
            "filesystem": partition.fstype,
            "removable": "removable" in partition.opts.lower(),
        }

        try:
            usage = psutil.disk_usage(partition.mountpoint)
            entry["total_gb"] = round(usage.total / 1024**3, 1)
            entry["free_gb"] = round(usage.free / 1024**3, 1)
            entry["percent_used"] = usage.percent
        except (PermissionError, OSError) as error:
            # An empty card reader or a locked volume is normal, not a
            # failure worth aborting the whole listing for.
            entry["error"] = str(error)

        drives.append(entry)

    return {"drives": drives, "count": len(drives)}


def list_directory(path: str, pattern: str = "*") -> dict[str, Any]:
    """List one directory, without descending into it."""

    target = Path(path).expanduser()

    if not target.exists():
        raise FileNotFoundError(f"No such path: {target}")

    if not target.is_dir():
        raise NotADirectoryError(f"Not a directory: {target}")

    directories: list[dict[str, Any]] = []
    files: list[dict[str, Any]] = []
    truncated = False

    for index, entry in enumerate(sorted(target.iterdir(), key=lambda p: p.name.lower())):
        if index >= MAX_DIRECTORY_ENTRIES:
            truncated = True
            break

        if not fnmatch.fnmatch(entry.name, pattern):
            continue

        try:
            stat = entry.stat()
        except (PermissionError, OSError):
            continue

        record = {
            "name": entry.name,
            "path": str(entry),
            "modified": stat.st_mtime,
        }

        if entry.is_dir():
            directories.append(record)
        else:
            record["size_bytes"] = stat.st_size
            files.append(record)

    return {
        "path": str(target),
        "directories": directories,
        "files": files,
        "truncated": truncated,
    }


def read_file(path: str, max_bytes: int = MAX_READ_BYTES) -> dict[str, Any]:
    """Read a text file, truncating rather than refusing when it is large."""

    target = Path(path).expanduser()

    if not target.exists():
        raise FileNotFoundError(f"No such file: {target}")

    if target.is_dir():
        raise IsADirectoryError(f"That is a directory, not a file: {target}")

    size = target.stat().st_size
    limit = min(int(max_bytes), MAX_READ_BYTES)

    with target.open("rb") as handle:
        raw = handle.read(limit)

    # Decode leniently: a stray byte in a log file should not turn a
    # successful read into an error the model has to work around.
    text = raw.decode("utf-8", errors="replace")

    return {
        "path": str(target),
        "size_bytes": size,
        "truncated": size > limit,
        "content": text,
    }


def search_files(
    root: str,
    pattern: str = "*",
    contains: str | None = None,
    max_results: int = MAX_SEARCH_RESULTS,
) -> dict[str, Any]:
    """Walk ``root`` for files matching ``pattern``, optionally grepping them.

    ``contains`` only inspects files with a text-ish suffix, so a search
    across a drive does not try to read every binary it passes.
    """

    start = Path(root).expanduser()

    if not start.exists():
        raise FileNotFoundError(f"No such path: {start}")

    limit = min(int(max_results), MAX_SEARCH_RESULTS)
    needle = contains.lower() if contains else None

    matches: list[dict[str, Any]] = []
    scanned = 0

    for current_root, directory_names, file_names in os.walk(start, onerror=lambda _: None):
        directory_names[:] = [name for name in directory_names if not _skipped(name)]

        for file_name in file_names:
            if not fnmatch.fnmatch(file_name, pattern):
                continue

            candidate = Path(current_root) / file_name
            scanned += 1

            if needle is not None:
                if candidate.suffix.lower() not in _TEXT_SUFFIXES:
                    continue

                try:
                    with candidate.open("rb") as handle:
                        blob = handle.read(MAX_READ_BYTES)
                except (PermissionError, OSError):
                    continue

                haystack = blob.decode("utf-8", errors="ignore").lower()

                if needle not in haystack:
                    continue

            try:
                size = candidate.stat().st_size
            except (PermissionError, OSError):
                size = None

            matches.append({
                "path": str(candidate),
                "name": file_name,
                "size_bytes": size,
            })

            if len(matches) >= limit:
                return {
                    "root": str(start),
                    "matches": matches,
                    "truncated": True,
                    "scanned": scanned,
                }

    return {
        "root": str(start),
        "matches": matches,
        "truncated": False,
        "scanned": scanned,
    }


def write_file(path: str, content: str, append: bool = False) -> dict[str, Any]:
    """Write a file. CONFIRM tier - Ella approves each call.

    An existing file is copied to ``<name>.kora-backup`` before being
    overwritten, so an approved-but-wrong write is still recoverable.
    """

    target = Path(path).expanduser()
    target.parent.mkdir(parents=True, exist_ok=True)

    backup: str | None = None

    if target.exists() and not append:
        backup_path = target.with_suffix(target.suffix + ".kora-backup")
        shutil.copy2(target, backup_path)
        backup = str(backup_path)

    mode = "a" if append else "w"

    with target.open(mode, encoding="utf-8") as handle:
        handle.write(content)

    return {
        "path": str(target),
        "bytes_written": len(content.encode("utf-8")),
        "appended": append,
        "backup": backup,
    }


def delete_path(path: str) -> dict[str, Any]:
    """Move a file or directory to a quarantine folder. CONFIRM tier.

    Nothing is actually destroyed. The project already treats "rejected
    is not deleted" as a rule (see ``quarantine/`` in the self-development
    loop) and the same rule applies here: Kora can un-delete, Ella can
    empty the folder herself when she means it.
    """

    from config.settings import QUARANTINE_DIRECTORY

    target = Path(path).expanduser()

    if not target.exists():
        raise FileNotFoundError(f"No such path: {target}")

    destination_root = Path(QUARANTINE_DIRECTORY) / "deleted"
    destination_root.mkdir(parents=True, exist_ok=True)

    destination = destination_root / target.name
    counter = 1

    while destination.exists():
        destination = destination_root / f"{target.stem}_{counter}{target.suffix}"
        counter += 1

    shutil.move(str(target), str(destination))

    return {
        "deleted": str(target),
        "moved_to": str(destination),
        "note": "Recoverable from quarantine until you empty it yourself.",
    }


def build_capabilities() -> list[Capability]:
    """Every file capability, with its schema and permission tier."""

    return [
        Capability(
            name="list_drives",
            description=(
                "List every drive currently mounted on this computer, with free "
                "and total space and whether it is removable. Call this when Ella "
                "asks about disk space, storage, or a drive she plugged in, and "
                "before searching for a file when you do not know which drive it "
                "is on."
            ),
            tier=Tier.AUTO,
            input_schema={"type": "object", "properties": {}, "required": []},
            handler=list_drives,
            summarize=lambda _: "list attached drives",
        ),
        Capability(
            name="list_directory",
            description=(
                "List the immediate contents of one directory, without recursing. "
                "Use this to explore a location Ella names, or to check what is in "
                "a folder before reading or changing anything in it."
            ),
            tier=Tier.AUTO,
            input_schema={
                "type": "object",
                "properties": {
                    "path": {
                        "type": "string",
                        "description": "Absolute path to the directory, e.g. D:\\Project-Kora",
                    },
                    "pattern": {
                        "type": "string",
                        "description": "Optional glob to filter names, e.g. *.py. Defaults to everything.",
                    },
                },
                "required": ["path"],
            },
            handler=list_directory,
            summarize=lambda args: f"list {args.get('path')}",
        ),
        Capability(
            name="read_file",
            description=(
                "Read the contents of a text file from any drive. Large files are "
                "truncated rather than refused. Call this whenever answering Ella "
                "accurately depends on what is actually in a file, instead of "
                "guessing from its name."
            ),
            tier=Tier.AUTO,
            input_schema={
                "type": "object",
                "properties": {
                    "path": {"type": "string", "description": "Absolute path to the file."},
                    "max_bytes": {
                        "type": "integer",
                        "description": "Optional cap on how much to read.",
                    },
                },
                "required": ["path"],
            },
            handler=read_file,
            summarize=lambda args: f"read {args.get('path')}",
        ),
        Capability(
            name="search_files",
            description=(
                "Search a directory tree for files by name pattern, and optionally "
                "for files whose text contains a string. Use this when Ella "
                "describes a file but does not know where it is. Searching a whole "
                "drive is slow - start from the most specific directory you can."
            ),
            tier=Tier.AUTO,
            input_schema={
                "type": "object",
                "properties": {
                    "root": {"type": "string", "description": "Directory to search from."},
                    "pattern": {
                        "type": "string",
                        "description": "Filename glob, e.g. *.pdf or invoice*.",
                    },
                    "contains": {
                        "type": "string",
                        "description": "Optional text that must appear inside the file.",
                    },
                    "max_results": {"type": "integer"},
                },
                "required": ["root"],
            },
            handler=search_files,
            summarize=lambda args: f"search {args.get('root')} for {args.get('pattern', '*')}",
        ),
        Capability(
            name="write_file",
            description=(
                "Create or overwrite a text file. Requires Ella's approval. An "
                "existing file is backed up alongside itself first. Use this only "
                "when Ella has asked for a file to be created or changed."
            ),
            tier=Tier.CONFIRM,
            input_schema={
                "type": "object",
                "properties": {
                    "path": {"type": "string"},
                    "content": {"type": "string"},
                    "append": {
                        "type": "boolean",
                        "description": "Append instead of overwriting. Skips the backup.",
                    },
                },
                "required": ["path", "content"],
            },
            handler=write_file,
            summarize=lambda args: (
                f"{'append to' if args.get('append') else 'write'} {args.get('path')} "
                f"({len(str(args.get('content', '')))} chars)"
            ),
        ),
        Capability(
            name="delete_path",
            description=(
                "Move a file or folder to Kora's quarantine folder. Requires Ella's "
                "approval. Nothing is permanently destroyed - it stays recoverable "
                "until Ella empties quarantine herself."
            ),
            tier=Tier.CONFIRM,
            input_schema={
                "type": "object",
                "properties": {"path": {"type": "string"}},
                "required": ["path"],
            },
            handler=delete_path,
            summarize=lambda args: f"delete {args.get('path')} (to quarantine)",
        ),
    ]
