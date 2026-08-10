"""Deterministic policy gates for automatic post-promotion merge decisions."""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum

from self_development.proposal import Proposal, ProposalRisk


class MergeDecision(str, Enum):
    """How a promoted candidate should be finalized."""

    AUTO_MERGE = "AUTO_MERGE"
    REQUIRE_MANUAL_APPROVAL = "REQUIRE_MANUAL_APPROVAL"
    DENY = "DENY"


@dataclass
class MergeOutcome:
    """Structured decision from the automatic merge policy."""

    decision: MergeDecision
    reason: str


class AutomaticMergeSystem:
    """Apply deterministic merge policy on top of evaluation/promotion results."""

    def __init__(self, allow_medium_risk_auto_merge: bool = False) -> None:
        self.allow_medium_risk_auto_merge = allow_medium_risk_auto_merge

    def decide(
        self,
        proposal: Proposal,
        evaluation_verdict: str,
        promotion_status: str,
        probation_satisfied: bool,
    ) -> MergeOutcome:
        """Return whether the proposal may auto-merge or needs manual approval."""

        if promotion_status != "PROMOTED":
            return MergeOutcome(
                decision=MergeDecision.DENY,
                reason=(
                    "Automatic merge denied because promotion did not complete "
                    f"successfully (status={promotion_status})."
                ),
            )

        if evaluation_verdict in {"REJECT", "INCONCLUSIVE"}:
            return MergeOutcome(
                decision=MergeDecision.DENY,
                reason=(
                    "Automatic merge denied because evaluation verdict was "
                    f"{evaluation_verdict}."
                ),
            )

        if not probation_satisfied:
            return MergeOutcome(
                decision=MergeDecision.REQUIRE_MANUAL_APPROVAL,
                reason=(
                    "Automatic merge requires manual approval because probation "
                    "is not yet satisfied."
                ),
            )

        if proposal.risk == ProposalRisk.HIGH:
            return MergeOutcome(
                decision=MergeDecision.REQUIRE_MANUAL_APPROVAL,
                reason=(
                    "Automatic merge requires manual approval for high-risk "
                    "proposals."
                ),
            )

        if proposal.risk == ProposalRisk.MEDIUM and not self.allow_medium_risk_auto_merge:
            return MergeOutcome(
                decision=MergeDecision.REQUIRE_MANUAL_APPROVAL,
                reason=(
                    "Automatic merge requires manual approval for medium-risk "
                    "proposals under current policy."
                ),
            )

        return MergeOutcome(
            decision=MergeDecision.AUTO_MERGE,
            reason="Automatic merge approved by deterministic policy gates.",
        )
