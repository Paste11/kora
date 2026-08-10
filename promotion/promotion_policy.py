"""Deterministic AUTOMATIC / MANUAL / DENIED promotion decisions.

Purpose
-------
An evaluation verdict alone (``evaluation.evaluator.EvaluationVerdict``)
is not quite the same question as "should this be promoted without a
human in the loop." This module is the single place that turns a
verdict plus a few promotion-specific thresholds
(``config.supervisor_config.PromotionConfig``) into one of three
policy decisions.

Responsibilities
-----------------
- Map ``EvaluationVerdict.PROMOTE`` (with a high enough score) to
  ``PromotionDecision.AUTOMATIC``.
- Map ``EvaluationVerdict.MANUAL_REVIEW`` to ``PromotionDecision.MANUAL``.
- Map ``EvaluationVerdict.REJECT`` and ``EvaluationVerdict.INCONCLUSIVE``
  to ``PromotionDecision.DENIED``.
- Additionally require that rollback and backup verification are
  available (per ``PromotionConfig.require_rollback_verified`` /
  ``require_backup_verified``) before ever allowing ``AUTOMATIC``; a
  candidate that would otherwise auto-promote is downgraded to
  ``MANUAL`` if the safety net itself cannot be confirmed.

Inputs
------
An ``EvaluationOutcome`` (or just its verdict/score), a
``PromotionConfig``, and flags describing whether rollback/backup
verification succeeded for this candidate.

Outputs
-------
A ``PromotionDecision`` plus a human-readable reason.

Dependencies
------------
``evaluation.evaluator.EvaluationVerdict``,
``config.supervisor_config.PromotionConfig``.

Failure Modes
--------------
None; this module only classifies already-computed data.

Future Expansion
-----------------
- Per-risk-category overrides (e.g. always MANUAL for anything touching
  the tokenizer, regardless of score).
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum

from config.supervisor_config import PromotionConfig
from evaluation.evaluator import EvaluationVerdict


class PromotionDecision(str, Enum):
    """What the promotion pipeline should do next for a candidate."""

    AUTOMATIC = "AUTOMATIC"
    MANUAL = "MANUAL"
    DENIED = "DENIED"


@dataclass
class PromotionPolicyResult:
    """The decision reached plus why."""

    decision: PromotionDecision
    reason: str


class PromotionPolicy:
    """Turns an evaluation verdict into an AUTOMATIC/MANUAL/DENIED decision."""

    def __init__(self, config: PromotionConfig | None = None) -> None:
        self.config = config or PromotionConfig()

    def decide(
        self,
        verdict: EvaluationVerdict,
        score: float,
        rollback_verified: bool = True,
        backup_verified: bool = True,
    ) -> PromotionPolicyResult:
        """Decide whether ``verdict``/``score`` may be promoted automatically."""

        if verdict == EvaluationVerdict.INCONCLUSIVE:
            return PromotionPolicyResult(
                decision=PromotionDecision.DENIED,
                reason="Evaluation was inconclusive; nothing can be promoted from it.",
            )

        if verdict == EvaluationVerdict.REJECT:
            return PromotionPolicyResult(
                decision=PromotionDecision.DENIED,
                reason="Candidate was rejected by evaluation.",
            )

        if verdict == EvaluationVerdict.MANUAL_REVIEW:
            return PromotionPolicyResult(
                decision=PromotionDecision.MANUAL,
                reason="Candidate requires manual review before promotion.",
            )

        # From here, verdict == PROMOTE.
        if score < self.config.minimum_evaluation_score:
            return PromotionPolicyResult(
                decision=PromotionDecision.MANUAL,
                reason=(
                    f"Score {score:.2f} is below the automatic promotion "
                    f"threshold {self.config.minimum_evaluation_score:.2f}."
                ),
            )

        if self.config.require_rollback_verified and not rollback_verified:
            return PromotionPolicyResult(
                decision=PromotionDecision.MANUAL,
                reason="Rollback capability could not be verified for this candidate.",
            )

        if self.config.require_backup_verified and not backup_verified:
            return PromotionPolicyResult(
                decision=PromotionDecision.MANUAL,
                reason="Backup could not be verified for this candidate.",
            )

        return PromotionPolicyResult(
            decision=PromotionDecision.AUTOMATIC,
            reason="Candidate passed evaluation and every safety precondition.",
        )
