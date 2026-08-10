from __future__ import annotations

import shutil
from pathlib import Path


def check_storage(payload: dict) -> dict:
    drive = payload.get("drive", "C:\\")

    path = Path(drive)

    if not path.exists():
        raise FileNotFoundError(
            f"Drive does not exist: {drive}"
        )

    total, used, free = shutil.disk_usage(path)

    gb = 1024 ** 3

    return {
        "drive": drive,
        "total_gb": round(total / gb, 2),
        "used_gb": round(used / gb, 2),
        "free_gb": round(free / gb, 2),
        "percent_used": round(
            used / total * 100,
            2,
        ),
    }