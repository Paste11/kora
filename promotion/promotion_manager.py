"""Coordinates the full candidate promotion workflow.

Purpose
-------
This is the single place that turns an evaluation result into an actual
production change: staging the candidate into the inactive slot,
optionally simulating it there, flipping the active slot, verifying the
result, and — if verification fails — automatically rolling back. It
implements the charter-mandated sequence (risk analysis -> permission
verification -> simulation -> backup -> execution -> verification ->
audit logging -> rollback if needed) using the collaborators already
built for each step, rather than re-implementing any of them.

Design note on "backup": unlike a generic file change, a slot-based
promotion's own reversibility mechanism *is* the previous slot's
untouched contents (see ``slot_manager.py``). A separate
``rollback.RollbackManager`` backup of the entire production tree
would be redundant with (and far heavier than) that design, so this
module does not call it for the slot switch itself.

Responsibilities
-----------------
- Look up a candidate's latest evaluation report and let
  ``promotion_policy.PromotionPolicy`` decide AUTOMATIC/MANUAL/DENIED.
- For a DENIED decision: reject the candidate and stop.
- For a MANUAL decision: stop and report ``MANUAL_REVIEW`` without
  touching any slot; a human can force promotion afterward.
- For an AUTOMATIC decision (or an explicit human override): stage,
  optionally simulate, switch, and verify, rolling back automatically
  if post-switch verification fails.
- Begin probation tracking for a candidate that completes promotion.

Inputs
------
A candidate id (plus optional rollback/backup-verified flags for the
policy check, and an optional ``force`` override for human-approved
manual promotions).

Outputs
-------
A ``PromotionResult`` describing what happened and, for
promoted/rolled-back outcomes, the resulting ``SlotSnapshot``.

Dependencies
------------
``self_development.candidate_manager.CandidateManager``,
``evaluation.evaluation_report.EvaluationReportStore``,
``promotion.promotion_policy.PromotionPolicy``,
``promotion.slot_manager.SlotManager``,
``promotion.probation_monitor.ProbationMonitor``,
``supervisor.health_check.HealthCheckRunner`` (optional, for
pre/post-switch verification), ``core.audit_log.AuditLog``.

Failure Modes
--------------
- No evaluation report exists yet for the candidate -> ``RuntimeError``
  (nothing can be promoted without having been evaluated first).
- Post-switch verification fails -> the slot is automatically flipped
  back and the result is reported as ``ROLLED_BACK``; production is
  never left pointing at an unverified candidate.

Future Expansion
-----------------
- Multi-stage canary rollout instead of an immediate full switch.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from pathlib import Path
from typing import Callable

from core.audit_log import AuditLog
from evaluation.evaluation_report import EvaluationReportStore
from evaluation.evaluator import EvaluationVerdict
from promotion.probation_monitor import ProbationMonitor
from promotion.promotion_policy import PromotionDecision, PromotionPolicy
from promotion.slot_manager import SlotManager, SlotSnapshot
from self_development.candidate_manager import CandidateManager
from supervisor.health_check import HealthCheck, HealthCheckRunner


class PromotionStatus(str, Enum):
    """The outcome of attempting to promote (or reject) a candidate."""

    PROMOTED = "PROMOTED"
    MANUAL_REVIEW = "MANUAL_REVIEW"
    DENIED = "DENIED"
    ROLLED_BACK = "ROLLED_BACK"


@dataclass
class PromotionResult:
    """What happened when a candidate was promoted, rejected, or rolled back."""

    status: PromotionStatus
    candidate_id: str
    reason: str
    slot_snapshot: SlotSnapshot | None = None


HealthCheckFactory = Callable[[Path], list[HealthCheck]]


class PromotionManager:
    """Coordinates the full stage -> simulate -> switch -> verify workflow."""

    def __init__(
        self,
        candidate_manager: CandidateManager,
        slot_manager: SlotManager,
        policy: PromotionPolicy | None = None,
        probation_monitor: ProbationMonitor | None = None,
        evaluation_report_store: EvaluationReportStore | None = None,
        health_check_runner: HealthCheckRunner | None = None,
        pre_switch_health_checks: HealthCheckFactory | None = None,
        post_switch_health_checks: HealthCheckFactory | None = None,
        audit_log: AuditLog | None = None,
    ) -> None:
        self.candidate_manager = candidate_manager
        self.slot_manager = slot_manager
        self.policy = policy or PromotionPolicy()
        self.probation_monitor = probation_monitor or ProbationMonitor()
        self.evaluation_report_store = evaluation_report_store or EvaluationReportStore()
        self.health_check_runner = health_check_runner or HealthCheckRunner()
        self.pre_switch_health_checks = pre_switch_health_checks
        self.post_switch_health_checks = post_switch_health_checks
        self.audit = audit_log or AuditLog()

    def promote(
        self,
        candidate_id: str,
        rollback_verified: bool = True,
        backup_verified: bool = True,
        force: bool = False,
    ) -> PromotionResult:
        """Attempt to promote ``candidate_id`` to production.

        ``force=True`` bypasses the policy check entirely (used when a
        human explicitly approves a candidate that previously came back
        as ``MANUAL_REVIEW``); every other safeguard (simulation,
        switch, verification, automatic rollback) still applies.
        """

        candidate = self.candidate_manager.load_candidate(candidate_id)

        if force:
            decision = PromotionDecision.AUTOMATIC
            decision_reason = "Manually approved by an operator."
        else:
            reports = self.evaluation_report_store.list_reports(
                candidate_id=candidate_id
            )

            if not reports:
                raise RuntimeError(
                    f"No evaluation report exists for candidate: {candidate_id}"
                )

            latest_report = reports[0]
            policy_result = self.policy.decide(
                verdict=EvaluationVerdict(latest_report.verdict),
                score=latest_report.score,
                rollback_verified=rollback_verified,
                backup_verified=backup_verified,
            )
            decision = policy_result.decision
            decision_reason = policy_result.reason

        if decision == PromotionDecision.DENIED:
            self.candidate_manager.reject_candidate(candidate_id, decision_reason)

            self.audit.record(
                action="promotion_denied",
                status="completed",
                module="promotion.promotion_manager",
                details={"candidate_id": candidate_id, "reason": decision_reason},
            )

            return PromotionResult(
                status=PromotionStatus.DENIED,
                candidate_id=candidate_id,
                reason=decision_reason,
            )

        if decision == PromotionDecision.MANUAL:
            self.audit.record(
                action="promotion_requires_manual_review",
                status="pending",
                module="promotion.promotion_manager",
                risk="medium",
                details={"candidate_id": candidate_id, "reason": decision_reason},
            )

            return PromotionResult(
                status=PromotionStatus.MANUAL_REVIEW,
                candidate_id=candidate_id,
                reason=decision_reason,
            )

        # AUTOMATIC (or a forced, human-approved promotion) from here on.
        staged_directory = self.slot_manager.stage_candidate(
            Path(candidate.candidate_directory)
        )

        if self.pre_switch_health_checks is not None:
            simulation_report = self.health_check_runner.run(
                self.pre_switch_health_checks(staged_directory)
            )

            if not simulation_report.overall_passed:
                reason = (
                    "Pre-switch simulation failed: "
                    + ", ".join(
                        result.name
                        for result in simulation_report.failed_required_checks
                    )
                )

                self.audit.record(
                    action="promotion_simulation_failed",
                    status="failed",
                    module="promotion.promotion_manager",
                    risk="medium",
                    details={"candidate_id": candidate_id, "reason": reason},
                )

                return PromotionResult(
                    status=PromotionStatus.DENIED,
                    candidate_id=candidate_id,
                    reason=reason,
                )

        snapshot = self.slot_manager.switch(reason=f"Promoting candidate {candidate_id}")

        if self.post_switch_health_checks is not None:
            verification_report = self.health_check_runner.run(
                self.post_switch_health_checks(Path(snapshot.active_directory))
            )

            if not verification_report.overall_passed:
                reason = (
                    "Post-switch verification failed: "
                    + ", ".join(
                        result.name
                        for result in verification_report.failed_required_checks
                    )
                )

                rolled_back_snapshot = self.slot_manager.rollback_to_previous(
                    reason=f"Automatic rollback: {reason}"
                )

                self.audit.record(
                    action="promotion_rolled_back",
                    status="failed",
                    module="promotion.promotion_manager",
                    risk="high",
                    details={"candidate_id": candidate_id, "reason": reason},
                )

                return PromotionResult(
                    status=PromotionStatus.ROLLED_BACK,
                    candidate_id=candidate_id,
                    reason=reason,
                    slot_snapshot=rolled_back_snapshot,
                )

        self.candidate_manager.promote_candidate(candidate_id)
        self.probation_monitor.begin(candidate_id)

        self.audit.record(
            action="promotion_completed",
            status="completed",
            module="promotion.promotion_manager",
            details={"candidate_id": candidate_id},
        )

        return PromotionResult(
            status=PromotionStatus.PROMOTED,
            candidate_id=candidate_id,
            reason="Candidate promoted and probation started.",
            slot_snapshot=snapshot,
        )

    def reject(self, candidate_id: str, reason: str) -> PromotionResult:
        """Reject a candidate without ever touching a production slot."""

        self.candidate_manager.reject_candidate(candidate_id, reason)

        self.audit.record(
            action="promotion_rejected",
            status="completed",
            module="promotion.promotion_manager",
            details={"candidate_id": candidate_id, "reason": reason},
        )

        return PromotionResult(
            status=PromotionStatus.DENIED, candidate_id=candidate_id, reason=reason
        )

    def rollback_promotion(self, candidate_id: str, reason: str) -> PromotionResult:
        """Flip production back to the previous slot for a candidate that failed probation.

        This only reverses the slot pointer; quarantining the failed
        candidate's own files is the responsibility of
        ``supervisor.recovery_manager.RecoveryManager``, which this
        module deliberately does not duplicate.
        """

        snapshot = self.slot_manager.rollback_to_previous(reason=reason)
        self.probation_monitor.end(candidate_id)

        self.audit.record(
            action="promotion_manual_rollback",
            status="completed",
            module="promotion.promotion_manager",
            risk="high",
            details={"candidate_id": candidate_id, "reason": reason},
        )

        return PromotionResult(
            status=PromotionStatus.ROLLED_BACK,
            candidate_id=candidate_id,
            reason=reason,
            slot_snapshot=snapshot,
        )
