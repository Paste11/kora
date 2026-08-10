"""Reading the machine's live state: CPU, memory, disks, processes.

All read-only, so all AUTO tier. This is what makes routine checks
possible without pestering Ella every five minutes.
"""

from __future__ import annotations

import platform
import time
from typing import Any

from kora_os.capabilities.registry import Capability
from kora_os.permissions.gate import Tier


def system_status() -> dict[str, Any]:
    """A single snapshot of how this computer is doing right now."""

    import psutil

    memory = psutil.virtual_memory()
    boot_time = psutil.boot_time()

    disks: list[dict[str, Any]] = []

    for partition in psutil.disk_partitions(all=False):
        try:
            usage = psutil.disk_usage(partition.mountpoint)
        except (PermissionError, OSError):
            continue

        disks.append({
            "mount": partition.mountpoint,
            "total_gb": round(usage.total / 1024**3, 1),
            "free_gb": round(usage.free / 1024**3, 1),
            "percent_used": usage.percent,
        })

    return {
        "hostname": platform.node(),
        "os": f"{platform.system()} {platform.release()}",
        "cpu": {
            "model": platform.processor(),
            "cores_physical": psutil.cpu_count(logical=False),
            "cores_logical": psutil.cpu_count(logical=True),
            # A short interval keeps this responsive; a 0-interval call
            # returns a meaningless value on the first invocation.
            "percent": psutil.cpu_percent(interval=0.3),
        },
        "memory": {
            "total_gb": round(memory.total / 1024**3, 1),
            "available_gb": round(memory.available / 1024**3, 1),
            "percent_used": memory.percent,
        },
        "disks": disks,
        "uptime_hours": round((time.time() - boot_time) / 3600, 1),
    }


def list_processes(name_contains: str | None = None, limit: int = 25) -> dict[str, Any]:
    """The heaviest running processes, optionally filtered by name."""

    import psutil

    processes: list[dict[str, Any]] = []

    for process in psutil.process_iter(["pid", "name", "memory_info", "cpu_percent"]):
        try:
            info = process.info
            process_name = info.get("name") or ""

            if name_contains and name_contains.lower() not in process_name.lower():
                continue

            memory_info = info.get("memory_info")

            processes.append({
                "pid": info.get("pid"),
                "name": process_name,
                "memory_mb": round(memory_info.rss / 1024**2, 1) if memory_info else None,
                "cpu_percent": info.get("cpu_percent"),
            })
        except (psutil.NoSuchProcess, psutil.AccessDenied):
            continue

    processes.sort(key=lambda item: item.get("memory_mb") or 0, reverse=True)

    return {
        "processes": processes[: int(limit)],
        "total_matching": len(processes),
    }


def build_capabilities() -> list[Capability]:
    return [
        Capability(
            name="system_status",
            description=(
                "Get a live snapshot of this computer: CPU load, memory use, free "
                "space on every disk, and uptime. Call this when Ella asks how the "
                "machine is doing, why something is slow, or about disk space."
            ),
            tier=Tier.AUTO,
            input_schema={"type": "object", "properties": {}, "required": []},
            handler=system_status,
            summarize=lambda _: "read system status",
        ),
        Capability(
            name="list_processes",
            description=(
                "List running processes sorted by memory use, optionally filtered by "
                "name. Call this when Ella asks what is running, what is using "
                "memory, or whether a specific program is open."
            ),
            tier=Tier.AUTO,
            input_schema={
                "type": "object",
                "properties": {
                    "name_contains": {
                        "type": "string",
                        "description": "Only include processes whose name contains this.",
                    },
                    "limit": {"type": "integer", "description": "Max rows. Default 25."},
                },
                "required": [],
            },
            handler=list_processes,
            summarize=lambda args: (
                f"list processes matching '{args['name_contains']}'"
                if args.get("name_contains")
                else "list running processes"
            ),
        ),
    ]
