"""Unit tests for self_development.automatic_merge_system."""

from __future__ import annotations

from self_development.automatic_merge_system import (
    AutomaticMergeSystem,
    MergeDecision,
)
from self_development.proposal import Proposal, ProposalRisk


def _proposal(risk: ProposalRisk) -> Proposal:
    return Proposal.new(
        description="Policy test proposal",
        reason="Validate merge policy gates",
        affected_files=["sample_module/greeter.py"],
        risk=risk,
        estimated_benefit="none",
        author="tester",
    )


def test_low_risk_promoted_probation_satisfied_allows_auto_merge() -> None:
    system = AutomaticMergeSystem()
    outcome = system.decide(
        proposal=_proposal(ProposalRisk.LOW),
        evaluation_verdict="PROMOTE",
        promotion_status="PROMOTED",
        probation_satisfied=True,
    )
    assert outcome.decision == MergeDecision.AUTO_MERGE


def test_high_risk_requires_manual_approval_even_when_promoted() -> None:
    system = AutomaticMergeSystem()
    outcome = system.decide(
        proposal=_proposal(ProposalRisk.HIGH),
        evaluation_verdict="PROMOTE",
        promotion_status="PROMOTED",
        probation_satisfied=True,
    )
    assert outcome.decision == MergeDecision.REQUIRE_MANUAL_APPROVAL


def test_failed_promotion_denies_auto_merge() -> None:
    system = AutomaticMergeSystem()
    outcome = system.decide(
        proposal=_proposal(ProposalRisk.LOW),
        evaluation_verdict="PROMOTE",
        promotion_status="DENIED",
        probation_satisfied=True,
    )
    assert outcome.decision == MergeDecision.DENY


def test_inconclusive_evaluation_denies_auto_merge() -> None:
    system = AutomaticMergeSystem()
    outcome = system.decide(
        proposal=_proposal(ProposalRisk.LOW),
        evaluation_verdict="INCONCLUSIVE",
        promotion_status="PROMOTED",
        probation_satisfied=True,
    )
    assert outcome.decision == MergeDecision.DENY


def test_medium_risk_requires_manual_by_default() -> None:
    system = AutomaticMergeSystem()
    outcome = system.decide(
        proposal=_proposal(ProposalRisk.MEDIUM),
        evaluation_verdict="PROMOTE",
        promotion_status="PROMOTED",
        probation_satisfied=True,
    )
    assert outcome.decision == MergeDecision.REQUIRE_MANUAL_APPROVAL


def test_medium_risk_can_be_enabled_for_auto_merge() -> None:
    system = AutomaticMergeSystem(allow_medium_risk_auto_merge=True)
    outcome = system.decide(
        proposal=_proposal(ProposalRisk.MEDIUM),
        evaluation_verdict="PROMOTE",
        promotion_status="PROMOTED",
        probation_satisfied=True,
    )
    assert outcome.decision == MergeDecision.AUTO_MERGE


def test_unsatisfied_probation_requires_manual_approval() -> None:
    system = AutomaticMergeSystem()
    outcome = system.decide(
        proposal=_proposal(ProposalRisk.LOW),
        evaluation_verdict="PROMOTE",
        promotion_status="PROMOTED",
        probation_satisfied=False,
    )
    assert outcome.decision == MergeDecision.REQUIRE_MANUAL_APPROVAL
