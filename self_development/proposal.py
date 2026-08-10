"""The unit of change in Kora's self-development pipeline.

Purpose
-------
A ``Proposal`` is a structured description of a self modification Kora
wants to make (or that Ella wants Kora to attempt). It is deliberately
inert: creating a proposal has no side effects on the filesystem or the
running system. It only becomes meaningful once it is placed in a
``ProposalQueue`` and moves through the approve/reject workflow defined
by the Project Kora charter.

Responsibilities
-----------------
- Define the fields every proposal must carry.
- Provide a safe constructor (``Proposal.new``) that fills in
  identifiers, timestamps, and a derived priority.
- Provide serialization helpers used by ``proposal_queue.py`` to persist
  proposals to SQLite.

Inputs
------
A human- or Kora-authored description of a change, the reasoning behind
it, which files it would touch, its risk level, and its estimated
benefit.

Outputs
-------
Immutable-in-spirit ``Proposal`` dataclass instances (fields can be
changed, but callers should treat status transitions as the only
mutation, and only through the queue).

Dependencies
------------
None outside the standard library.

Failure Modes
--------------
- An unknown risk or status string raises ``ValueError`` immediately
  (fail fast) instead of silently defaulting.

Future Expansion
-----------------
- Attaching benchmark results or test reports directly to a proposal.
- Linking proposals to the ``Candidate`` they eventually produced.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
from enum import Enum
from typing import Any
from uuid import uuid4


class ProposalRisk(str, Enum):
    """How risky Kora believes a proposed change is."""

    LOW = "low"
    MEDIUM = "medium"
    HIGH = "high"


class ProposalStatus(str, Enum):
    """Where a proposal sits in the self-development workflow."""

    PENDING = "pending"
    APPROVED = "approved"
    MANUAL_REVIEW = "manual_review"
    REJECTED = "rejected"
    ARCHIVED = "archived"


# Lower number = higher priority = considered sooner. Low-risk proposals
# are cheap to evaluate and reverse, so they default to a higher
# priority than high-risk ones, all else being equal.
_RISK_PRIORITY: dict[ProposalRisk, int] = {
    ProposalRisk.LOW: 0,
    ProposalRisk.MEDIUM: 10,
    ProposalRisk.HIGH: 20,
}


@dataclass
class Proposal:
    """A proposed self modification, before any code has been written."""

    proposal_id: str
    created_at: str
    description: str
    reason: str
    affected_files: list[str]
    risk: ProposalRisk
    estimated_benefit: str
    status: ProposalStatus
    author: str
    priority: int
    rejection_reason: str | None = field(default=None)

    @classmethod
    def new(
        cls,
        description: str,
        reason: str,
        affected_files: list[str],
        risk: ProposalRisk | str,
        estimated_benefit: str,
        author: str,
        priority: int | None = None,
    ) -> "Proposal":
        """Create a new, pending proposal with a generated id and timestamp."""

        resolved_risk = (
            risk if isinstance(risk, ProposalRisk) else ProposalRisk(risk)
        )

        if not description.strip():
            raise ValueError("A proposal must have a non-empty description.")

        if not affected_files:
            raise ValueError(
                "A proposal must name at least one affected file."
            )

        return cls(
            proposal_id=str(uuid4()),
            created_at=datetime.now().isoformat(timespec="microseconds"),
            description=description,
            reason=reason,
            affected_files=list(affected_files),
            risk=resolved_risk,
            estimated_benefit=estimated_benefit,
            status=ProposalStatus.PENDING,
            author=author,
            priority=(
                priority
                if priority is not None
                else _RISK_PRIORITY[resolved_risk]
            ),
        )

    def to_row(self) -> dict[str, Any]:
        """Flatten this proposal into a SQLite-friendly dict of columns."""

        return {
            "proposal_id": self.proposal_id,
            "created_at": self.created_at,
            "description": self.description,
            "reason": self.reason,
            "affected_files": self.affected_files,
            "risk": self.risk.value,
            "estimated_benefit": self.estimated_benefit,
            "status": self.status.value,
            "author": self.author,
            "priority": self.priority,
            "rejection_reason": self.rejection_reason,
        }

    @classmethod
    def from_row(cls, row: dict[str, Any]) -> "Proposal":
        """Reconstruct a proposal from a row previously produced by ``to_row``."""

        return cls(
            proposal_id=row["proposal_id"],
            created_at=row["created_at"],
            description=row["description"],
            reason=row["reason"],
            affected_files=list(row["affected_files"]),
            risk=ProposalRisk(row["risk"]),
            estimated_benefit=row["estimated_benefit"],
            status=ProposalStatus(row["status"]),
            author=row["author"],
            priority=int(row["priority"]),
            rejection_reason=row.get("rejection_reason"),
        )
