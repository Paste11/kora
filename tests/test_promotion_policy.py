"""Unit tests for promotion.promotion_policy."""

from __future__ import annotations

import pytest

from config.supervisor_config import PromotionConfig
from evaluation.evaluator import EvaluationVerdict
from promotion.promotion_policy import PromotionDecision, PromotionPolicy


@pytest.fixture
def policy() -> PromotionPolicy:
    return PromotionPolicy(config=PromotionConfig())


def test_promote_verdict_with_high_score_yields_automatic(policy: PromotionPolicy) -> None:
    result = policy.decide(verdict=EvaluationVerdict.PROMOTE, score=0.95)

    assert result.decision == PromotionDecision.AUTOMATIC


def test_reject_verdict_yields_denied(policy: PromotionPolicy) -> None:
    result = policy.decide(verdict=EvaluationVerdict.REJECT, score=0.2)

    assert result.decision == PromotionDecision.DENIED


def test_inconclusive_verdict_yields_denied(policy: PromotionPolicy) -> None:
    result = policy.decide(verdict=EvaluationVerdict.INCONCLUSIVE, score=0.0)

    assert result.decision == PromotionDecision.DENIED


def test_manual_review_verdict_yields_manual(policy: PromotionPolicy) -> None:
    result = policy.decide(verdict=EvaluationVerdict.MANUAL_REVIEW, score=0.9)

    assert result.decision == PromotionDecision.MANUAL


def test_promote_verdict_below_threshold_yields_manual() -> None:
    policy = PromotionPolicy(config=PromotionConfig(minimum_evaluation_score=0.9))
    result = policy.decide(verdict=EvaluationVerdict.PROMOTE, score=0.8)

    assert result.decision == PromotionDecision.MANUAL


def test_promote_verdict_with_unverified_rollback_yields_manual(
    policy: PromotionPolicy,
) -> None:
    result = policy.decide(
        verdict=EvaluationVerdict.PROMOTE, score=0.95, rollback_verified=False
    )

    assert result.decision == PromotionDecision.MANUAL


def test_promote_verdict_with_unverified_backup_yields_manual(
    policy: PromotionPolicy,
) -> None:
    result = policy.decide(
        verdict=EvaluationVerdict.PROMOTE, score=0.95, backup_verified=False
    )

    assert result.decision == PromotionDecision.MANUAL


def test_rollback_verification_not_required_when_configured_off() -> None:
    policy = PromotionPolicy(config=PromotionConfig(require_rollback_verified=False))
    result = policy.decide(
        verdict=EvaluationVerdict.PROMOTE, score=0.95, rollback_verified=False
    )

    assert result.decision == PromotionDecision.AUTOMATIC


def test_reason_is_always_populated(policy: PromotionPolicy) -> None:
    result = policy.decide(verdict=EvaluationVerdict.PROMOTE, score=0.95)

    assert result.reason
