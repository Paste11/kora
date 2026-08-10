"""Unit tests for self_development.proposal_queue.ProposalQueue."""

from __future__ import annotations

from pathlib import Path

import pytest

from core.audit_log import AuditLog
from self_development.proposal import Proposal, ProposalRisk, ProposalStatus
from self_development.proposal_queue import ProposalQueue


@pytest.fixture
def queue(tmp_path: Path) -> ProposalQueue:
    audit = AuditLog(log_directory=tmp_path / "logs")
    instance = ProposalQueue(
        database_path=tmp_path / "proposals.db",
        audit_log=audit,
    )
    yield instance
    instance.close()


def _make_proposal(risk: ProposalRisk = ProposalRisk.LOW, **overrides) -> Proposal:
    defaults = dict(
        description="Improve something.",
        reason="Because it can be better.",
        affected_files=["a.py"],
        risk=risk,
        estimated_benefit="Better performance.",
        author="kora",
    )
    defaults.update(overrides)
    return Proposal.new(**defaults)


def test_add_then_get_round_trips(queue: ProposalQueue) -> None:
    proposal = _make_proposal()
    queue.add(proposal)

    fetched = queue.get(proposal.proposal_id)

    assert fetched == proposal


def test_add_duplicate_id_raises(queue: ProposalQueue) -> None:
    proposal = _make_proposal()
    queue.add(proposal)

    with pytest.raises(ValueError):
        queue.add(proposal)


def test_get_unknown_id_raises_key_error(queue: ProposalQueue) -> None:
    with pytest.raises(KeyError):
        queue.get("does-not-exist")


def test_approve_transitions_pending_to_approved(queue: ProposalQueue) -> None:
    proposal = _make_proposal()
    queue.add(proposal)

    approved = queue.approve(proposal.proposal_id)

    assert approved.status == ProposalStatus.APPROVED


def test_approve_non_pending_raises(queue: ProposalQueue) -> None:
    proposal = _make_proposal()
    queue.add(proposal)
    queue.approve(proposal.proposal_id)

    with pytest.raises(ValueError):
        queue.approve(proposal.proposal_id)


def test_reject_records_reason(queue: ProposalQueue) -> None:
    proposal = _make_proposal()
    queue.add(proposal)

    rejected = queue.reject(proposal.proposal_id, reason="Too risky right now.")

    assert rejected.status == ProposalStatus.REJECTED
    assert rejected.rejection_reason == "Too risky right now."


def test_reject_from_approved_is_allowed(queue: ProposalQueue) -> None:
    proposal = _make_proposal()
    queue.add(proposal)
    queue.approve(proposal.proposal_id)

    rejected = queue.reject(proposal.proposal_id, reason="Benchmarks regressed.")

    assert rejected.status == ProposalStatus.REJECTED


def test_mark_manual_review_from_approved_is_allowed(queue: ProposalQueue) -> None:
    proposal = _make_proposal()
    queue.add(proposal)
    queue.approve(proposal.proposal_id)

    updated = queue.mark_manual_review(
        proposal.proposal_id,
        reason="High-risk change requires Ella approval.",
    )

    assert updated.status == ProposalStatus.MANUAL_REVIEW
    assert updated.rejection_reason == "High-risk change requires Ella approval."


def test_mark_manual_review_from_pending_raises(queue: ProposalQueue) -> None:
    proposal = _make_proposal()
    queue.add(proposal)

    with pytest.raises(ValueError):
        queue.mark_manual_review(proposal.proposal_id, reason="needs review")


def test_reject_already_rejected_raises(queue: ProposalQueue) -> None:
    proposal = _make_proposal()
    queue.add(proposal)
    queue.reject(proposal.proposal_id, reason="No.")

    with pytest.raises(ValueError):
        queue.reject(proposal.proposal_id, reason="Still no.")


def test_archive_requires_terminal_status(queue: ProposalQueue) -> None:
    proposal = _make_proposal()
    queue.add(proposal)

    with pytest.raises(ValueError):
        queue.archive(proposal.proposal_id)


def test_archive_after_rejection_succeeds(queue: ProposalQueue) -> None:
    proposal = _make_proposal()
    queue.add(proposal)
    queue.reject(proposal.proposal_id, reason="No.")

    archived = queue.archive(proposal.proposal_id)

    assert archived.status == ProposalStatus.ARCHIVED


def test_archive_twice_raises(queue: ProposalQueue) -> None:
    proposal = _make_proposal()
    queue.add(proposal)
    queue.reject(proposal.proposal_id, reason="No.")
    queue.archive(proposal.proposal_id)

    with pytest.raises(ValueError):
        queue.archive(proposal.proposal_id)


def test_list_orders_by_priority_then_creation_time(queue: ProposalQueue) -> None:
    high = _make_proposal(risk=ProposalRisk.HIGH, description="High risk one.")
    low = _make_proposal(risk=ProposalRisk.LOW, description="Low risk one.")
    medium = _make_proposal(risk=ProposalRisk.MEDIUM, description="Medium risk one.")

    queue.add(high)
    queue.add(low)
    queue.add(medium)

    ordered = queue.list()

    assert [proposal.proposal_id for proposal in ordered] == [
        low.proposal_id,
        medium.proposal_id,
        high.proposal_id,
    ]


def test_list_filters_by_status(queue: ProposalQueue) -> None:
    pending = _make_proposal(description="Still pending.")
    approved = _make_proposal(description="Already approved.")

    queue.add(pending)
    queue.add(approved)
    queue.approve(approved.proposal_id)

    pending_only = queue.list(status=ProposalStatus.PENDING)

    assert [proposal.proposal_id for proposal in pending_only] == [pending.proposal_id]


def test_search_matches_description_and_reason(queue: ProposalQueue) -> None:
    match = _make_proposal(
        description="Refactor the tokenizer.",
        reason="Vocabulary handling is inconsistent.",
    )
    other = _make_proposal(description="Unrelated change.", reason="Unrelated reason.")

    queue.add(match)
    queue.add(other)

    results = queue.search("tokenizer")

    assert [proposal.proposal_id for proposal in results] == [match.proposal_id]
