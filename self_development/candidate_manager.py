"""Frozen candidate versions produced during self-development.

Purpose
-------
A candidate is a complete, frozen snapshot of a proposed change,
produced from a workspace once Kora believes it is ready for
evaluation. Freezing it into its own directory means later workspace
changes (or workspace cleanup) can never silently alter a candidate
that is still being tested or awaiting a decision.

Responsibilities
-----------------
- Copy a workspace's (or any) source directory into an isolated,
  versioned candidate directory.
- Track candidate lifecycle: pending -> promoted or pending -> rejected.
- Never delete a candidate's files outright; ``delete_candidate`` moves
  them into ``quarantine/`` and keeps the metadata row so history is
  always recoverable.

Inputs
------
A candidate name, the source directory to freeze, the reason for the
candidate, and the version identifier of its parent (the version it is
meant to improve on).

Outputs
-------
``CandidateRecord`` instances describing where the frozen snapshot
lives and its current status.

Dependencies
------------
``core.audit_log.AuditLog`` for a full audit trail.

Failure Modes
--------------
- Source directory does not exist -> ``FileNotFoundError``.
- Requesting an unknown candidate id -> ``KeyError``.
- Promoting or rejecting a candidate that is not ``pending`` ->
  ``ValueError`` describing the current status.

Future Expansion
-----------------
- Attaching benchmark/test results to a candidate before promotion.
- Diffing a candidate directly against its parent version.
"""

from __future__ import annotations

import shutil
import sqlite3
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any
from uuid import uuid4

from config.settings import (
    CANDIDATE_DATABASE_FILE,
    CANDIDATE_DIRECTORY,
    QUARANTINE_DIRECTORY,
)
from core.audit_log import AuditLog


@dataclass
class CandidateRecord:
    """Metadata describing one frozen candidate version."""

    candidate_id: str
    name: str
    version: int
    reason: str
    parent_version: str
    created_at: str
    candidate_directory: str
    status: str
    quarantine_directory: str | None
    rejection_reason: str | None


class CandidateManager:
    """Creates, evaluates, and retires frozen candidate versions."""

    def __init__(
        self,
        candidate_root: Path = CANDIDATE_DIRECTORY,
        quarantine_root: Path = QUARANTINE_DIRECTORY,
        database_path: Path = CANDIDATE_DATABASE_FILE,
        audit_log: AuditLog | None = None,
    ) -> None:
        self.candidate_root = Path(candidate_root)
        self.candidate_root.mkdir(parents=True, exist_ok=True)

        self.quarantine_root = Path(quarantine_root)
        self.quarantine_root.mkdir(parents=True, exist_ok=True)

        self.database_path = Path(database_path)
        self.database_path.parent.mkdir(parents=True, exist_ok=True)

        self.connection = sqlite3.connect(self.database_path)
        self.connection.row_factory = sqlite3.Row

        self.audit = audit_log or AuditLog()

        self._create_tables()

    def _create_tables(self) -> None:
        self.connection.execute(
            """
            CREATE TABLE IF NOT EXISTS candidates (
                candidate_id TEXT PRIMARY KEY,
                name TEXT NOT NULL,
                version INTEGER NOT NULL,
                reason TEXT NOT NULL,
                parent_version TEXT NOT NULL,
                created_at TEXT NOT NULL,
                candidate_directory TEXT NOT NULL,
                status TEXT NOT NULL,
                quarantine_directory TEXT,
                rejection_reason TEXT
            )
            """
        )

        self.connection.execute(
            """
            CREATE INDEX IF NOT EXISTS idx_candidates_name
            ON candidates(name)
            """
        )

        self.connection.execute(
            """
            CREATE INDEX IF NOT EXISTS idx_candidates_status
            ON candidates(status)
            """
        )

        self.connection.commit()

    def create_candidate(
        self,
        name: str,
        source_directory: Path,
        reason: str,
        parent_version: str,
    ) -> CandidateRecord:
        """Freeze ``source_directory`` into a new versioned candidate."""

        resolved_source = Path(source_directory).resolve()

        if not resolved_source.exists():
            raise FileNotFoundError(
                f"Candidate source directory does not exist: {resolved_source}"
            )

        candidate_id = (
            f"{datetime.now().strftime('%Y%m%d_%H%M%S_%f')}_{uuid4().hex[:8]}"
        )
        candidate_dir = self.candidate_root / candidate_id

        if resolved_source.is_dir():
            shutil.copytree(resolved_source, candidate_dir)
        else:
            candidate_dir.mkdir(parents=True)
            shutil.copy2(resolved_source, candidate_dir / resolved_source.name)

        version = self._next_version(name)

        record = CandidateRecord(
            candidate_id=candidate_id,
            name=name,
            version=version,
            reason=reason,
            parent_version=parent_version,
            created_at=datetime.now().isoformat(timespec="microseconds"),
            candidate_directory=str(candidate_dir),
            status="pending",
            quarantine_directory=None,
            rejection_reason=None,
        )

        self._insert(record)

        self.audit.record(
            action="create_candidate",
            status="pending",
            module="self_development",
            details={
                "candidate_id": candidate_id,
                "name": name,
                "version": version,
                "parent_version": parent_version,
                "reason": reason,
            },
        )

        return record

    def _next_version(self, name: str) -> int:
        row = self.connection.execute(
            "SELECT COUNT(*) AS count FROM candidates WHERE name = ?",
            (name,),
        ).fetchone()

        return int(row["count"]) + 1

    def _insert(self, record: CandidateRecord) -> None:
        self.connection.execute(
            """
            INSERT INTO candidates (
                candidate_id, name, version, reason, parent_version,
                created_at, candidate_directory, status,
                quarantine_directory, rejection_reason
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                record.candidate_id,
                record.name,
                record.version,
                record.reason,
                record.parent_version,
                record.created_at,
                record.candidate_directory,
                record.status,
                record.quarantine_directory,
                record.rejection_reason,
            ),
        )
        self.connection.commit()

    def load_candidate(self, candidate_id: str) -> CandidateRecord:
        row = self.connection.execute(
            "SELECT * FROM candidates WHERE candidate_id = ?",
            (candidate_id,),
        ).fetchone()

        if row is None:
            raise KeyError(f"Unknown candidate: {candidate_id}")

        return self._row_to_record(row)

    def list_candidates(self, status: str | None = None) -> list[CandidateRecord]:
        if status is None:
            rows = self.connection.execute(
                "SELECT * FROM candidates ORDER BY created_at DESC"
            ).fetchall()
        else:
            rows = self.connection.execute(
                "SELECT * FROM candidates WHERE status = ? ORDER BY created_at DESC",
                (status,),
            ).fetchall()

        return [self._row_to_record(row) for row in rows]

    def promote_candidate(self, candidate_id: str) -> CandidateRecord:
        record = self.load_candidate(candidate_id)

        if record.status != "pending":
            raise ValueError(
                f"Cannot promote a candidate with status: {record.status}"
            )

        self.connection.execute(
            "UPDATE candidates SET status = 'promoted' WHERE candidate_id = ?",
            (candidate_id,),
        )
        self.connection.commit()

        self.audit.record(
            action="promote_candidate",
            status="completed",
            module="self_development",
            details={"candidate_id": candidate_id, "name": record.name},
        )

        return self.load_candidate(candidate_id)

    def reject_candidate(self, candidate_id: str, reason: str) -> CandidateRecord:
        record = self.load_candidate(candidate_id)

        if record.status != "pending":
            raise ValueError(
                f"Cannot reject a candidate with status: {record.status}"
            )

        self.connection.execute(
            """
            UPDATE candidates
            SET status = 'rejected', rejection_reason = ?
            WHERE candidate_id = ?
            """,
            (reason, candidate_id),
        )
        self.connection.commit()

        self.audit.record(
            action="reject_candidate",
            status="completed",
            module="self_development",
            details={
                "candidate_id": candidate_id,
                "name": record.name,
                "reason": reason,
            },
        )

        return self.load_candidate(candidate_id)

    def delete_candidate(self, candidate_id: str) -> CandidateRecord:
        """Move a candidate's files into quarantine. Metadata is kept forever."""

        record = self.load_candidate(candidate_id)

        if record.status == "deleted":
            raise ValueError("Candidate has already been deleted.")

        candidate_dir = Path(record.candidate_directory)
        quarantine_dir = self.quarantine_root / record.candidate_id

        if candidate_dir.exists():
            shutil.move(str(candidate_dir), str(quarantine_dir))

        self.connection.execute(
            """
            UPDATE candidates
            SET status = 'deleted', quarantine_directory = ?
            WHERE candidate_id = ?
            """,
            (str(quarantine_dir), candidate_id),
        )
        self.connection.commit()

        self.audit.record(
            action="delete_candidate",
            status="completed",
            module="self_development",
            risk="medium",
            details={
                "candidate_id": candidate_id,
                "quarantine_directory": str(quarantine_dir),
            },
        )

        return self.load_candidate(candidate_id)

    def close(self) -> None:
        self.connection.close()

    @staticmethod
    def _row_to_record(row: sqlite3.Row) -> CandidateRecord:
        data: dict[str, Any] = dict(row)
        return CandidateRecord(**data)
