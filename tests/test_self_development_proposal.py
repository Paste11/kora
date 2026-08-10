"""Unit tests for self_development.proposal (Proposal dataclass)."""

from __future__ import annotations

import pytest

from self_development.proposal import Proposal, ProposalRisk, ProposalStatus


def test_new_creates_pending_proposal_with_generated_fields() -> None:
    proposal = Proposal.new(
        description="Speed up memory search.",
        reason="Search is O(n) and slow on large datasets.",
        affected_files=["memory/database.py"],
        risk=ProposalRisk.LOW,
        estimated_benefit="Faster recall for large memory stores.",
        author="kora",
    )

    assert proposal.proposal_id
    assert proposal.created_at
    assert proposal.status == ProposalStatus.PENDING
    assert proposal.rejection_reason is None
    assert proposal.affected_files == ["memory/database.py"]


def test_new_accepts_risk_as_plain_string() -> None:
    proposal = Proposal.new(
        description="Add caching layer.",
        reason="Repeated lookups are expensive.",
        affected_files=["knowledge/graph.py"],
        risk="medium",
        estimated_benefit="Lower latency.",
        author="kora",
    )

    assert proposal.risk == ProposalRisk.MEDIUM


def test_new_rejects_unknown_risk_string() -> None:
    with pytest.raises(ValueError):
        Proposal.new(
            description="Do something.",
            reason="Because.",
            affected_files=["a.py"],
            risk="catastrophic",
            estimated_benefit="?",
            author="kora",
        )


def test_new_rejects_empty_description() -> None:
    with pytest.raises(ValueError):
        Proposal.new(
            description="   ",
            reason="Because.",
            affected_files=["a.py"],
            risk=ProposalRisk.LOW,
            estimated_benefit="?",
            author="kora",
        )


def test_new_rejects_empty_affected_files() -> None:
    with pytest.raises(ValueError):
        Proposal.new(
            description="Do something.",
            reason="Because.",
            affected_files=[],
            risk=ProposalRisk.LOW,
            estimated_benefit="?",
            author="kora",
        )


def test_default_priority_ranks_low_risk_above_high_risk() -> None:
    low = Proposal.new(
        description="Low risk change.",
        reason="Safe.",
        affected_files=["a.py"],
        risk=ProposalRisk.LOW,
        estimated_benefit="Small win.",
        author="kora",
    )

    high = Proposal.new(
        description="High risk change.",
        reason="Risky.",
        affected_files=["b.py"],
        risk=ProposalRisk.HIGH,
        estimated_benefit="Big win.",
        author="kora",
    )

    assert low.priority < high.priority


def test_explicit_priority_overrides_risk_default() -> None:
    proposal = Proposal.new(
        description="Custom priority.",
        reason="Because.",
        affected_files=["a.py"],
        risk=ProposalRisk.HIGH,
        estimated_benefit="?",
        author="kora",
        priority=1,
    )

    assert proposal.priority == 1


def test_round_trips_through_row_serialization() -> None:
    original = Proposal.new(
        description="Round trip me.",
        reason="Testing serialization.",
        affected_files=["a.py", "b.py"],
        risk=ProposalRisk.MEDIUM,
        estimated_benefit="Confidence in persistence.",
        author="ella",
    )

    row = original.to_row()
    restored = Proposal.from_row(row)

    assert restored == original
