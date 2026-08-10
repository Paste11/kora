"""Persistent, priority-ordered queue of self-development proposals.

Purpose
-------
Every proposed self modification must be recorded durably, in order, and
with a full history of what happened to it (approved, rejected,
archived). This module is the single source of truth for that history.

Responsibilities
-----------------
- Persist proposals to SQLite so they survive process restarts.
- Enforce valid status transitions (pending -> approved/rejected,
  approved -> manual_review/rejected/archived,
  manual_review -> rejected/archived).
- Serve proposals back out in priority order (lowest ``priority`` value
  first, oldest first as a tiebreaker) for whatever component decides
  what Kora should work on next.
- Support free-text search across description and reason.

Inputs
------
``Proposal`` instances (see ``proposal.py``) and proposal ids for
status-transition operations.

Outputs
-------
``Proposal`` instances read back from the database, reconstructed with
their current status.

Dependencies
------------
``self_development.proposal`` for the data model, and
``core.audit_log.AuditLog`` for a permanent audit trail of every queue
operation.

Failure Modes
--------------
- Adding a proposal whose id already exists -> ``ValueError``.
- Requesting an unknown proposal id -> ``KeyError``.
- An invalid status transition (e.g. approving an already-rejected
  proposal) -> ``ValueError`` describing the current status.

Future Expansion
-----------------
- Weighting priority by estimated benefit, not just risk.
- Automatic expiry/archival of stale pending proposals.
"""

from __future__ import annotations

import json
import sqlite3
from pathlib import Path
from typing import Any

from config.settings import PROPOSAL_DATABASE_FILE
from core.audit_log import AuditLog
from self_development.proposal import Proposal, ProposalStatus


class ProposalQueue:
    """SQLite-backed store of self-development proposals."""

    def __init__(
        self,
        database_path: Path = PROPOSAL_DATABASE_FILE,
        audit_log: AuditLog | None = None,
    ) -> None:
        self.database_path = Path(database_path)
        self.database_path.parent.mkdir(parents=True, exist_ok=True)

        self.connection = sqlite3.connect(self.database_path)
        self.connection.row_factory = sqlite3.Row

        self.audit = audit_log or AuditLog()

        self._create_tables()

    def _create_tables(self) -> None:
        self.connection.execute(
            """
            CREATE TABLE IF NOT EXISTS proposals (
                proposal_id TEXT PRIMARY KEY,
                created_at TEXT NOT NULL,
                description TEXT NOT NULL,
                reason TEXT NOT NULL,
                affected_files TEXT NOT NULL,
                risk TEXT NOT NULL,
                estimated_benefit TEXT NOT NULL,
                status TEXT NOT NULL,
                author TEXT NOT NULL,
                priority INTEGER NOT NULL,
                rejection_reason TEXT
            )
            """
        )

        self.connection.execute(
            """
            CREATE INDEX IF NOT EXISTS idx_proposals_status
            ON proposals(status)
            """
        )

        self.connection.execute(
            """
            CREATE INDEX IF NOT EXISTS idx_proposals_priority
            ON proposals(priority, created_at)
            """
        )

        self.connection.commit()

    def add(self, proposal: Proposal) -> Proposal:
        """Persist a new proposal. Raises if the id already exists."""

        row = proposal.to_row()

        try:
            self.connection.execute(
                """
                INSERT INTO proposals (
                    proposal_id,
                    created_at,
                    description,
                    reason,
                    affected_files,
                    risk,
                    estimated_benefit,
                    status,
                    author,
                    priority,
                    rejection_reason
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    row["proposal_id"],
                    row["created_at"],
                    row["description"],
                    row["reason"],
                    json.dumps(row["affected_files"]),
                    row["risk"],
                    row["estimated_benefit"],
                    row["status"],
                    row["author"],
                    row["priority"],
                    row["rejection_reason"],
                ),
            )
        except sqlite3.IntegrityError as error:
            raise ValueError(
                f"A proposal with id {proposal.proposal_id} already exists."
            ) from error

        self.connection.commit()

        self.audit.record(
            action="add_proposal",
            status="pending",
            module="self_development",
            risk=row["risk"],
            details={
                "proposal_id": proposal.proposal_id,
                "description": proposal.description,
                "affected_files": row["affected_files"],
            },
        )

        return proposal

    def get(self, proposal_id: str) -> Proposal:
        row = self.connection.execute(
            "SELECT * FROM proposals WHERE proposal_id = ?",
            (proposal_id,),
        ).fetchone()

        if row is None:
            raise KeyError(f"Unknown proposal: {proposal_id}")

        return self._row_to_proposal(row)

    def approve(self, proposal_id: str) -> Proposal:
        proposal = self.get(proposal_id)

        if proposal.status != ProposalStatus.PENDING:
            raise ValueError(
                f"Cannot approve a proposal with status: {proposal.status.value}"
            )

        return self._set_status(proposal_id, ProposalStatus.APPROVED)

    def reject(self, proposal_id: str, reason: str) -> Proposal:
        proposal = self.get(proposal_id)

        if proposal.status not in {
            ProposalStatus.PENDING,
            ProposalStatus.APPROVED,
            ProposalStatus.MANUAL_REVIEW,
        }:
            raise ValueError(
                f"Cannot reject a proposal with status: {proposal.status.value}"
            )

        return self._set_status(
            proposal_id,
            ProposalStatus.REJECTED,
            rejection_reason=reason,
        )

    def mark_manual_review(self, proposal_id: str, reason: str) -> Proposal:
        proposal = self.get(proposal_id)

        if proposal.status != ProposalStatus.APPROVED:
            raise ValueError(
                "Only approved proposals can be moved to manual review."
            )

        return self._set_status(
            proposal_id,
            ProposalStatus.MANUAL_REVIEW,
            rejection_reason=reason,
        )

    def archive(self, proposal_id: str) -> Proposal:
        proposal = self.get(proposal_id)

        if proposal.status == ProposalStatus.ARCHIVED:
            raise ValueError("Proposal is already archived.")

        if proposal.status == ProposalStatus.PENDING:
            raise ValueError(
                "A pending proposal must be approved or rejected before "
                "it can be archived."
            )

        return self._set_status(proposal_id, ProposalStatus.ARCHIVED)

    def _set_status(
        self,
        proposal_id: str,
        status: ProposalStatus,
        rejection_reason: str | None = None,
    ) -> Proposal:
        self.connection.execute(
            """
            UPDATE proposals
            SET status = ?, rejection_reason = COALESCE(?, rejection_reason)
            WHERE proposal_id = ?
            """,
            (status.value, rejection_reason, proposal_id),
        )
        self.connection.commit()

        self.audit.record(
            action="update_proposal_status",
            status=status.value,
            module="self_development",
            details={
                "proposal_id": proposal_id,
                "rejection_reason": rejection_reason,
            },
        )

        return self.get(proposal_id)

    def list(
        self,
        status: ProposalStatus | None = None,
        limit: int = 100,
    ) -> list[Proposal]:
        """Return proposals in priority order (lowest priority value first)."""

        if status is None:
            rows = self.connection.execute(
                """
                SELECT * FROM proposals
                ORDER BY priority ASC, created_at ASC
                LIMIT ?
                """,
                (limit,),
            ).fetchall()
        else:
            rows = self.connection.execute(
                """
                SELECT * FROM proposals
                WHERE status = ?
                ORDER BY priority ASC, created_at ASC
                LIMIT ?
                """,
                (status.value, limit),
            ).fetchall()

        return [self._row_to_proposal(row) for row in rows]

    def search(self, query: str, limit: int = 50) -> list[Proposal]:
        rows = self.connection.execute(
            """
            SELECT * FROM proposals
            WHERE description LIKE ? OR reason LIKE ?
            ORDER BY priority ASC, created_at ASC
            LIMIT ?
            """,
            (f"%{query}%", f"%{query}%", limit),
        ).fetchall()

        return [self._row_to_proposal(row) for row in rows]

    def close(self) -> None:
        self.connection.close()

    @staticmethod
    def _row_to_proposal(row: sqlite3.Row) -> Proposal:
        data: dict[str, Any] = dict(row)
        data["affected_files"] = json.loads(data["affected_files"])
        return Proposal.from_row(data)
