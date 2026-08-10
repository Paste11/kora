"""Running commands on Ella's behalf. Always CONFIRM tier.

There is no allowlist here and no "safe command" shortcut. Ella chose
"confirm actions", and a shell command is the broadest action there is -
one string can move, delete, install, or exfiltrate. Every invocation
shows her the exact command and waits.
"""

from __future__ import annotations

import subprocess
from pathlib import Path
from typing import Any

from kora_os.capabilities.registry import Capability
from kora_os.permissions.gate import Tier
from kora_os.settings import COMMAND_TIMEOUT_SECONDS


def run_command(
    command: str,
    working_directory: str | None = None,
    timeout_seconds: int = COMMAND_TIMEOUT_SECONDS,
) -> dict[str, Any]:
    """Run one shell command and return its output. CONFIRM tier."""

    cwd = Path(working_directory).expanduser() if working_directory else None

    if cwd is not None and not cwd.is_dir():
        raise NotADirectoryError(f"Working directory does not exist: {cwd}")

    timeout = min(int(timeout_seconds), COMMAND_TIMEOUT_SECONDS)

    try:
        completed = subprocess.run(
            command,
            shell=True,
            capture_output=True,
            text=True,
            timeout=timeout,
            cwd=str(cwd) if cwd else None,
            # stdin is closed so an interactive prompt fails fast instead
            # of hanging until the timeout with nobody to answer it.
            stdin=subprocess.DEVNULL,
        )
    except subprocess.TimeoutExpired:
        return {
            "command": command,
            "timed_out": True,
            "timeout_seconds": timeout,
            "note": "Killed after the timeout. It may have been waiting for input.",
        }

    # Truncate: a build log can be megabytes, and the whole thing goes
    # into the context window otherwise.
    def _clip(text: str) -> str:
        return text if len(text) <= 20_000 else text[:20_000] + "\n...[truncated]"

    return {
        "command": command,
        "exit_code": completed.returncode,
        "stdout": _clip(completed.stdout),
        "stderr": _clip(completed.stderr),
        "working_directory": str(cwd) if cwd else None,
    }


def build_capabilities() -> list[Capability]:
    return [
        Capability(
            name="run_command",
            description=(
                "Run a shell command on this computer and return its output. "
                "Requires Ella's approval every time. Use this for things no other "
                "capability covers - running tests, git operations, launching a "
                "program. Prefer a dedicated capability when one exists: reading a "
                "file with read_file is cheaper and needs no approval."
            ),
            tier=Tier.CONFIRM,
            input_schema={
                "type": "object",
                "properties": {
                    "command": {
                        "type": "string",
                        "description": "The exact command line to run.",
                    },
                    "working_directory": {
                        "type": "string",
                        "description": "Directory to run it in. Defaults to Kora's own.",
                    },
                    "timeout_seconds": {"type": "integer"},
                },
                "required": ["command"],
            },
            handler=run_command,
            summarize=lambda args: f"run: {args.get('command')}",
        ),
    ]
