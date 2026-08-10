"""Source-code patch creation, validation, application, and reversal.

Purpose
-------
Kora's self-development workflow needs a safe way to describe, apply,
and undo a source-code modification. This module owns that capability.

Design Note
-----------
Each patch stores three artifacts on disk:

- A human-readable unified diff (``.diff``), generated with the
  standard library's ``difflib``, for audit and review purposes.
- A full "before" snapshot of the target file's contents.
- A full "after" snapshot of the target file's contents.

Applying or reversing a patch always uses the full snapshots rather
than re-deriving the change from the diff text. Reconstructing a file
purely from a unified diff requires re-implementing a patch-application
algorithm (the same job tools like GNU patch do); storing exact
snapshots instead is simpler, always exact, and lets every operation be
protected with a straightforward SHA-256 hash check before it touches a
real file. The diff file remains available for anyone (or Kora) who
wants to read what changed.

Responsibilities
-----------------
- Create a patch from a before/after pair of files.
- Validate that a target file is in the state a patch expects before
  applying or reversing it.
- Apply a patch (before -> after) and reverse it (after -> before).
- Track patch metadata and lifecycle (created -> applied -> reversed).

Inputs
------
An original file, a modified file, a human description, and the
production path the patch should eventually be applied to.

Outputs
-------
``PatchRecord`` instances describing the patch's artifacts, hashes, and
current status.

Dependencies
------------
``core.audit_log.AuditLog`` for a full audit trail of every patch
operation.

Failure Modes
--------------
- The target file's current content does not match the hash the patch
  expects for the requested operation -> ``RuntimeError`` (the patch
  cannot be safely applied/reversed).
- Applying a patch that is not in the ``created`` status, or reversing
  one that is not ``applied`` -> ``ValueError``.
- Requesting an unknown patch id -> ``KeyError``.

Future Expansion
-----------------
- Multi-file patches (currently one patch targets exactly one file).
- Binary file support (currently patches operate on UTF-8 text).
"""

from __future__ import annotations

import difflib
import hashlib
import sqlite3
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any
from uuid import uuid4

from config.settings import PATCH_DATABASE_FILE, PATCH_DIRECTORY
from core.audit_log import AuditLog


def _sha256_text(content: str) -> str:
    return hashlib.sha256(content.encode("utf-8")).hexdigest()


@dataclass
class PatchRecord:
    """Metadata describing one source-code patch."""

    patch_id: str
    patch_name: str
    description: str
    created_at: str
    target_path: str
    before_snapshot_path: str
    after_snapshot_path: str
    diff_path: str
    before_hash: str
    after_hash: str
    status: str


class PatchManager:
    """Creates, validates, applies, and reverses source-code patches."""

    def __init__(
        self,
        patch_root: Path = PATCH_DIRECTORY,
        database_path: Path = PATCH_DATABASE_FILE,
        audit_log: AuditLog | None = None,
    ) -> None:
        self.patch_root = Path(patch_root)
        self.patch_root.mkdir(parents=True, exist_ok=True)

        self.database_path = Path(database_path)
        self.database_path.parent.mkdir(parents=True, exist_ok=True)

        self.connection = sqlite3.connect(self.database_path)
        self.connection.row_factory = sqlite3.Row

        self.audit = audit_log or AuditLog()

        self._create_tables()

    def _create_tables(self) -> None:
        self.connection.execute(
            """
            CREATE TABLE IF NOT EXISTS patches (
                patch_id TEXT PRIMARY KEY,
                patch_name TEXT NOT NULL,
                description TEXT NOT NULL,
                created_at TEXT NOT NULL,
                target_path TEXT NOT NULL,
                before_snapshot_path TEXT NOT NULL,
                after_snapshot_path TEXT NOT NULL,
                diff_path TEXT NOT NULL,
                before_hash TEXT NOT NULL,
                after_hash TEXT NOT NULL,
                status TEXT NOT NULL
            )
            """
        )

        self.connection.execute(
            """
            CREATE INDEX IF NOT EXISTS idx_patches_status
            ON patches(status)
            """
        )

        self.connection.commit()

    def create_patch(
        self,
        patch_name: str,
        original_file: Path,
        modified_file: Path,
        description: str,
        target_path: Path | None = None,
    ) -> PatchRecord:
        """Create a patch describing the change from ``original_file`` to ``modified_file``.

        ``target_path`` is where the patch should eventually be applied
        in production; it defaults to ``original_file`` itself.
        """

        original_file = Path(original_file)
        modified_file = Path(modified_file)

        if not original_file.exists():
            raise FileNotFoundError(f"Original file does not exist: {original_file}")

        if not modified_file.exists():
            raise FileNotFoundError(f"Modified file does not exist: {modified_file}")

        before_content = original_file.read_text(encoding="utf-8")
        after_content = modified_file.read_text(encoding="utf-8")

        resolved_target = Path(target_path) if target_path is not None else original_file

        patch_id = f"{datetime.now().strftime('%Y%m%d_%H%M%S_%f')}_{uuid4().hex[:8]}"

        before_snapshot_path = self.patch_root / f"{patch_id}.before"
        after_snapshot_path = self.patch_root / f"{patch_id}.after"
        diff_path = self.patch_root / f"{patch_id}.diff"

        before_snapshot_path.write_text(before_content, encoding="utf-8")
        after_snapshot_path.write_text(after_content, encoding="utf-8")

        diff_lines = difflib.unified_diff(
            before_content.splitlines(keepends=True),
            after_content.splitlines(keepends=True),
            fromfile=str(original_file),
            tofile=str(modified_file),
        )
        diff_path.write_text("".join(diff_lines), encoding="utf-8")

        record = PatchRecord(
            patch_id=patch_id,
            patch_name=patch_name,
            description=description,
            created_at=datetime.now().isoformat(timespec="microseconds"),
            target_path=str(resolved_target.resolve()),
            before_snapshot_path=str(before_snapshot_path),
            after_snapshot_path=str(after_snapshot_path),
            diff_path=str(diff_path),
            before_hash=_sha256_text(before_content),
            after_hash=_sha256_text(after_content),
            status="created",
        )

        self._insert(record)

        self.audit.record(
            action="create_patch",
            status="created",
            module="self_development",
            details={
                "patch_id": patch_id,
                "patch_name": patch_name,
                "target_path": record.target_path,
                "description": description,
            },
        )

        return record

    def _insert(self, record: PatchRecord) -> None:
        self.connection.execute(
            """
            INSERT INTO patches (
                patch_id, patch_name, description, created_at, target_path,
                before_snapshot_path, after_snapshot_path, diff_path,
                before_hash, after_hash, status
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                record.patch_id,
                record.patch_name,
                record.description,
                record.created_at,
                record.target_path,
                record.before_snapshot_path,
                record.after_snapshot_path,
                record.diff_path,
                record.before_hash,
                record.after_hash,
                record.status,
            ),
        )
        self.connection.commit()

    def get_patch(self, patch_id: str) -> PatchRecord:
        row = self.connection.execute(
            "SELECT * FROM patches WHERE patch_id = ?",
            (patch_id,),
        ).fetchone()

        if row is None:
            raise KeyError(f"Unknown patch: {patch_id}")

        return self._row_to_record(row)

    def list_patches(self, status: str | None = None) -> list[PatchRecord]:
        if status is None:
            rows = self.connection.execute(
                "SELECT * FROM patches ORDER BY created_at DESC"
            ).fetchall()
        else:
            rows = self.connection.execute(
                "SELECT * FROM patches WHERE status = ? ORDER BY created_at DESC",
                (status,),
            ).fetchall()

        return [self._row_to_record(row) for row in rows]

    def validate_patch(
        self,
        patch_id: str,
        target_file: Path | None = None,
    ) -> bool:
        """Confirm the target file matches the state this patch expects.

        A ``created`` (not yet applied) patch expects the target to
        match its "before" snapshot. An ``applied`` patch expects the
        target to match its "after" snapshot (the state to verify
        before a reversal).
        """

        record = self.get_patch(patch_id)
        target = Path(target_file) if target_file is not None else Path(record.target_path)

        if not target.exists():
            raise FileNotFoundError(f"Patch target does not exist: {target}")

        current_hash = _sha256_text(target.read_text(encoding="utf-8"))

        if record.status == "applied":
            expected_hash = record.after_hash
            expected_state = "after (applied)"
        else:
            expected_hash = record.before_hash
            expected_state = "before (original)"

        if current_hash != expected_hash:
            raise RuntimeError(
                f"Patch '{patch_id}' failed validation: target file "
                f"{target} does not match the expected {expected_state} "
                "state. It may have been modified since this patch was "
                "created."
            )

        return True

    def apply_patch(self, patch_id: str, target_file: Path | None = None) -> PatchRecord:
        record = self.get_patch(patch_id)

        if record.status != "created":
            raise ValueError(
                f"Cannot apply a patch with status: {record.status}"
            )

        target = Path(target_file) if target_file is not None else Path(record.target_path)
        self.validate_patch(patch_id, target)

        after_content = Path(record.after_snapshot_path).read_text(encoding="utf-8")
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(after_content, encoding="utf-8")

        self._set_status(patch_id, "applied")

        self.audit.record(
            action="apply_patch",
            status="completed",
            module="self_development",
            details={"patch_id": patch_id, "target_path": str(target)},
        )

        return self.get_patch(patch_id)

    def reverse_patch(self, patch_id: str, target_file: Path | None = None) -> PatchRecord:
        record = self.get_patch(patch_id)

        if record.status != "applied":
            raise ValueError(
                f"Cannot reverse a patch with status: {record.status}"
            )

        target = Path(target_file) if target_file is not None else Path(record.target_path)
        self.validate_patch(patch_id, target)

        before_content = Path(record.before_snapshot_path).read_text(encoding="utf-8")
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(before_content, encoding="utf-8")

        self._set_status(patch_id, "reversed")

        self.audit.record(
            action="reverse_patch",
            status="completed",
            module="self_development",
            details={"patch_id": patch_id, "target_path": str(target)},
        )

        return self.get_patch(patch_id)

    def _set_status(self, patch_id: str, status: str) -> None:
        self.connection.execute(
            "UPDATE patches SET status = ? WHERE patch_id = ?",
            (status, patch_id),
        )
        self.connection.commit()

    def close(self) -> None:
        self.connection.close()

    @staticmethod
    def _row_to_record(row: sqlite3.Row) -> PatchRecord:
        data: dict[str, Any] = dict(row)
        return PatchRecord(**data)
