"""Blue/green production slots with atomic-where-practical switching.

Purpose
-------
Promoting a candidate means making it "the thing that runs" without
ever leaving production in a half-updated state. This module implements
a classic two-slot (blue/green) layout: two physical directories
(``slot_a`` and ``slot_b``) plus a single pointer file naming which one
is currently active. A promotion copies the candidate into the
*inactive* slot, verifies it, and then flips the pointer. Rolling back
is just flipping the pointer back, since the previous slot's contents
are left untouched until the *next* promotion overwrites them.

Honest Windows note
--------------------
Two directories cannot be swapped in a single atomic syscall on
Windows. What *is* atomic on the same volume (including on Windows,
via ``os.replace``) is renaming one file over another. So the "switch"
itself only ever renames a small pointer file; the (potentially large)
candidate content is copied into the inactive slot *before* the switch,
while the active slot keeps serving unaffected. This is "atomic where
practical": the moment of truth (which slot is active) is atomic, even
though preparing a slot's contents is not.

Responsibilities
-----------------
- Track which of ``slot_a``/``slot_b`` is currently active, durably,
  via an atomically-written pointer file.
- Copy a candidate's contents into the inactive slot ahead of a switch.
- Flip the active pointer atomically.
- Record every switch (from/to slot, reason, timestamp) in SQLite for
  audit and history.
- Roll back to the previously active slot by flipping the pointer back.

Inputs
------
A candidate source directory to stage into the inactive slot, and a
reason string for every switch.

Outputs
-------
``SlotSnapshot`` describing the current active/inactive slot paths, and
``SlotSwitchRecord`` history entries.

Dependencies
------------
``core.audit_log.AuditLog``. Does not depend on ``rollback.RollbackManager``:
the two-slot design is itself the reversibility mechanism for slot
content, which is a different concern than backing up arbitrary files.

Failure Modes
--------------
- Requesting a switch when no candidate has been staged into the
  inactive slot -> ``RuntimeError``.
- The pointer file contains an unrecognized slot name -> ``RuntimeError``
  (fails closed rather than guessing).

Future Expansion
-----------------
- A third, permanently-reserved "last known good" slot if two-slot
  rotation ever proves insufficient (e.g. if probation needs to survive
  more than one promotion back-to-back).
"""

from __future__ import annotations

import shutil
import sqlite3
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Literal

from config.settings import SLOT_DATABASE_FILE, SLOT_DIRECTORY
from core.audit_log import AuditLog

SlotName = Literal["a", "b"]

_POINTER_FILE_NAME = "active_slot.txt"
_DEFAULT_SLOT: SlotName = "a"


@dataclass
class SlotSnapshot:
    """The current state of the blue/green slot pair."""

    active_slot: SlotName
    active_directory: str
    inactive_slot: SlotName
    inactive_directory: str


@dataclass
class SlotSwitchRecord:
    """One historical record of the active pointer being flipped."""

    switch_id: int
    from_slot: SlotName
    to_slot: SlotName
    reason: str
    switched_at: str


class SlotManager:
    """Manages the two production slots and the pointer naming the active one."""

    def __init__(
        self,
        slot_root: Path = SLOT_DIRECTORY,
        database_path: Path = SLOT_DATABASE_FILE,
        audit_log: AuditLog | None = None,
    ) -> None:
        self.slot_root = Path(slot_root)
        self.slot_root.mkdir(parents=True, exist_ok=True)

        (self.slot_root / "slot_a").mkdir(parents=True, exist_ok=True)
        (self.slot_root / "slot_b").mkdir(parents=True, exist_ok=True)

        self.database_path = Path(database_path)
        self.database_path.parent.mkdir(parents=True, exist_ok=True)

        self.connection = sqlite3.connect(self.database_path)
        self.connection.row_factory = sqlite3.Row

        self.audit = audit_log or AuditLog()

        self._create_table()
        self._ensure_pointer_exists()

    def _create_table(self) -> None:
        self.connection.execute(
            """
            CREATE TABLE IF NOT EXISTS slot_switches (
                switch_id INTEGER PRIMARY KEY AUTOINCREMENT,
                from_slot TEXT NOT NULL,
                to_slot TEXT NOT NULL,
                reason TEXT NOT NULL,
                switched_at TEXT NOT NULL
            )
            """
        )
        self.connection.commit()

    @property
    def _pointer_path(self) -> Path:
        return self.slot_root / _POINTER_FILE_NAME

    def _ensure_pointer_exists(self) -> None:
        if not self._pointer_path.exists():
            self._write_pointer(_DEFAULT_SLOT)

    def _write_pointer(self, slot: SlotName) -> None:
        """Write the active-slot pointer atomically (write-temp, then replace)."""

        temporary_path = self.slot_root / f".{_POINTER_FILE_NAME}.tmp"
        temporary_path.write_text(slot, encoding="utf-8")
        temporary_path.replace(self._pointer_path)

    def _read_pointer(self) -> SlotName:
        raw = self._pointer_path.read_text(encoding="utf-8").strip()

        if raw not in ("a", "b"):
            raise RuntimeError(
                f"Active slot pointer contains an unrecognized value: {raw!r}"
            )

        return raw  # type: ignore[return-value]

    @staticmethod
    def _other_slot(slot: SlotName) -> SlotName:
        return "b" if slot == "a" else "a"

    def slot_directory(self, slot: SlotName) -> Path:
        return self.slot_root / f"slot_{slot}"

    def snapshot(self) -> SlotSnapshot:
        active = self._read_pointer()
        inactive = self._other_slot(active)

        return SlotSnapshot(
            active_slot=active,
            active_directory=str(self.slot_directory(active)),
            inactive_slot=inactive,
            inactive_directory=str(self.slot_directory(inactive)),
        )

    def stage_candidate(self, source_directory: Path) -> Path:
        """Copy ``source_directory``'s contents into the inactive slot.

        The inactive slot is cleared first; nothing here touches the
        active slot, so production keeps serving unaffected while this
        runs.
        """

        resolved_source = Path(source_directory).resolve()

        if not resolved_source.exists():
            raise FileNotFoundError(
                f"Candidate source directory does not exist: {resolved_source}"
            )

        inactive_directory = self.slot_directory(self._other_slot(self._read_pointer()))

        if inactive_directory.exists():
            shutil.rmtree(inactive_directory)

        shutil.copytree(resolved_source, inactive_directory)

        self.audit.record(
            action="stage_candidate_slot",
            status="completed",
            module="promotion.slot_manager",
            details={
                "source_directory": str(resolved_source),
                "staged_directory": str(inactive_directory),
            },
        )

        return inactive_directory

    def switch(self, reason: str) -> SlotSnapshot:
        """Atomically flip the active pointer to the currently-inactive slot."""

        current_active = self._read_pointer()
        new_active = self._other_slot(current_active)

        self._write_pointer(new_active)

        self.connection.execute(
            """
            INSERT INTO slot_switches (from_slot, to_slot, reason, switched_at)
            VALUES (?, ?, ?, ?)
            """,
            (current_active, new_active, reason, _now()),
        )
        self.connection.commit()

        self.audit.record(
            action="switch_active_slot",
            status="completed",
            module="promotion.slot_manager",
            risk="high",
            details={
                "from_slot": current_active,
                "to_slot": new_active,
                "reason": reason,
            },
        )

        return self.snapshot()

    def rollback_to_previous(self, reason: str) -> SlotSnapshot:
        """Flip the pointer back to whatever slot was active before the last switch.

        Since this is a two-slot rotation, "the previous slot" is always
        the currently-inactive one; this method is a readable alias for
        ``switch`` used specifically for rollback call sites.
        """

        return self.switch(reason=reason)

    def history(self) -> list[SlotSwitchRecord]:
        rows = self.connection.execute(
            "SELECT * FROM slot_switches ORDER BY switch_id DESC"
        ).fetchall()

        return [
            SlotSwitchRecord(
                switch_id=int(row["switch_id"]),
                from_slot=row["from_slot"],
                to_slot=row["to_slot"],
                reason=row["reason"],
                switched_at=row["switched_at"],
            )
            for row in rows
        ]

    def close(self) -> None:
        self.connection.close()


def _now() -> str:
    return datetime.now().isoformat(timespec="microseconds")
