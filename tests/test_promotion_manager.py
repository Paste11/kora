"""Unit tests for promotion.promotion_manager."""

from __future__ import annotations

from pathlib import Path

import pytest

from config.supervisor_config import PromotionConfig
from core.audit_log import AuditLog
from evaluation.evaluation_report import EvaluationReport, EvaluationReportStore, new_report_id
from promotion.probation_monitor import ProbationMonitor
from promotion.promotion_manager import PromotionManager, PromotionStatus
from promotion.promotion_policy import PromotionPolicy
from promotion.slot_manager import SlotManager
from self_development.candidate_manager import CandidateManager
from supervisor.health_check import CheckOutcome, CheckSeverity, HealthCheck


@pytest.fixture
def audit_log(tmp_path: Path) -> AuditLog:
    return AuditLog(log_directory=tmp_path / "logs")


@pytest.fixture
def candidate_manager(tmp_path: Path, audit_log: AuditLog) -> CandidateManager:
    return CandidateManager(
        candidate_root=tmp_path / "candidates",
        quarantine_root=tmp_path / "quarantine",
        database_path=tmp_path / "candidates.db",
        audit_log=audit_log,
    )


@pytest.fixture
def slot_manager(tmp_path: Path, audit_log: AuditLog) -> SlotManager:
    return SlotManager(
        slot_root=tmp_path / "slots",
        database_path=tmp_path / "slots.db",
        audit_log=audit_log,
    )


@pytest.fixture
def report_store(tmp_path: Path) -> EvaluationReportStore:
    return EvaluationReportStore(
        database_path=tmp_path / "reports.db",
        report_directory=tmp_path / "reports",
    )


def _make_candidate(candidate_manager: CandidateManager, tmp_path: Path, name: str = "kora") -> str:
    source = tmp_path / f"{name}_source"
    source.mkdir()
    (source / "app.py").write_text("print('candidate')", encoding="utf-8")

    record = candidate_manager.create_candidate(
        name=name,
        source_directory=source,
        reason="test candidate",
        parent_version="v1",
    )
    return record.candidate_id


def _save_report(
    report_store: EvaluationReportStore, candidate_id: str, verdict: str, score: float
) -> None:
    report_store.save(
        EvaluationReport(
            report_id=new_report_id(),
            candidate_id=candidate_id,
            verdict=verdict,
            score=score,
            created_at="2024-01-01T00:00:00",
        )
    )


@pytest.fixture
def promotion_manager(
    candidate_manager: CandidateManager,
    slot_manager: SlotManager,
    report_store: EvaluationReportStore,
    audit_log: AuditLog,
) -> PromotionManager:
    return PromotionManager(
        candidate_manager=candidate_manager,
        slot_manager=slot_manager,
        policy=PromotionPolicy(config=PromotionConfig()),
        probation_monitor=ProbationMonitor(audit_log=audit_log),
        evaluation_report_store=report_store,
        audit_log=audit_log,
    )


def test_promote_with_no_evaluation_report_raises(
    promotion_manager: PromotionManager,
    candidate_manager: CandidateManager,
    tmp_path: Path,
) -> None:
    candidate_id = _make_candidate(candidate_manager, tmp_path)

    with pytest.raises(RuntimeError):
        promotion_manager.promote(candidate_id)


def test_promote_verdict_reject_denies_and_marks_candidate_rejected(
    promotion_manager: PromotionManager,
    candidate_manager: CandidateManager,
    report_store: EvaluationReportStore,
    tmp_path: Path,
) -> None:
    candidate_id = _make_candidate(candidate_manager, tmp_path)
    _save_report(report_store, candidate_id, verdict="REJECT", score=0.2)

    result = promotion_manager.promote(candidate_id)

    assert result.status == PromotionStatus.DENIED
    assert candidate_manager.load_candidate(candidate_id).status == "rejected"


def test_promote_verdict_manual_review_does_not_touch_slots(
    promotion_manager: PromotionManager,
    candidate_manager: CandidateManager,
    report_store: EvaluationReportStore,
    slot_manager: SlotManager,
    tmp_path: Path,
) -> None:
    candidate_id = _make_candidate(candidate_manager, tmp_path)
    _save_report(report_store, candidate_id, verdict="MANUAL_REVIEW", score=0.9)

    before = slot_manager.snapshot()
    result = promotion_manager.promote(candidate_id)
    after = slot_manager.snapshot()

    assert result.status == PromotionStatus.MANUAL_REVIEW
    assert before == after
    assert candidate_manager.load_candidate(candidate_id).status == "pending"


def test_promote_verdict_promote_with_high_score_succeeds(
    promotion_manager: PromotionManager,
    candidate_manager: CandidateManager,
    report_store: EvaluationReportStore,
    tmp_path: Path,
) -> None:
    candidate_id = _make_candidate(candidate_manager, tmp_path)
    _save_report(report_store, candidate_id, verdict="PROMOTE", score=0.95)

    result = promotion_manager.promote(candidate_id)

    assert result.status == PromotionStatus.PROMOTED
    assert candidate_manager.load_candidate(candidate_id).status == "promoted"
    assert result.slot_snapshot is not None


def test_promote_begins_probation_tracking(
    promotion_manager: PromotionManager,
    candidate_manager: CandidateManager,
    report_store: EvaluationReportStore,
    tmp_path: Path,
) -> None:
    candidate_id = _make_candidate(candidate_manager, tmp_path)
    _save_report(report_store, candidate_id, verdict="PROMOTE", score=0.95)

    promotion_manager.promote(candidate_id)
    check = promotion_manager.probation_monitor.check(candidate_id)

    assert check is not None


def test_promote_with_failing_pre_switch_simulation_does_not_switch(
    candidate_manager: CandidateManager,
    slot_manager: SlotManager,
    report_store: EvaluationReportStore,
    audit_log: AuditLog,
    tmp_path: Path,
) -> None:
    candidate_id = _make_candidate(candidate_manager, tmp_path)
    _save_report(report_store, candidate_id, verdict="PROMOTE", score=0.95)

    def failing_checks(directory: Path) -> list[HealthCheck]:
        return [
            HealthCheck(
                name="always_fails",
                severity=CheckSeverity.REQUIRED,
                run=lambda: CheckOutcome(passed=False, message="simulation failed"),
            )
        ]

    manager = PromotionManager(
        candidate_manager=candidate_manager,
        slot_manager=slot_manager,
        policy=PromotionPolicy(config=PromotionConfig()),
        probation_monitor=ProbationMonitor(audit_log=audit_log),
        evaluation_report_store=report_store,
        pre_switch_health_checks=failing_checks,
        audit_log=audit_log,
    )

    before = slot_manager.snapshot()
    result = manager.promote(candidate_id)
    after = slot_manager.snapshot()

    assert result.status == PromotionStatus.DENIED
    assert before.active_slot == after.active_slot


def test_promote_with_failing_post_switch_verification_rolls_back(
    candidate_manager: CandidateManager,
    slot_manager: SlotManager,
    report_store: EvaluationReportStore,
    audit_log: AuditLog,
    tmp_path: Path,
) -> None:
    candidate_id = _make_candidate(candidate_manager, tmp_path)
    _save_report(report_store, candidate_id, verdict="PROMOTE", score=0.95)

    def failing_checks(directory: Path) -> list[HealthCheck]:
        return [
            HealthCheck(
                name="always_fails",
                severity=CheckSeverity.REQUIRED,
                run=lambda: CheckOutcome(passed=False, message="verification failed"),
            )
        ]

    manager = PromotionManager(
        candidate_manager=candidate_manager,
        slot_manager=slot_manager,
        policy=PromotionPolicy(config=PromotionConfig()),
        probation_monitor=ProbationMonitor(audit_log=audit_log),
        evaluation_report_store=report_store,
        post_switch_health_checks=failing_checks,
        audit_log=audit_log,
    )

    before = slot_manager.snapshot()
    result = manager.promote(candidate_id)
    after = slot_manager.snapshot()

    assert result.status == PromotionStatus.ROLLED_BACK
    # Rolled back to the original active slot.
    assert before.active_slot == after.active_slot
    # Candidate was never marked promoted since verification failed.
    assert candidate_manager.load_candidate(candidate_id).status == "pending"


def test_reject_marks_candidate_rejected_without_touching_slots(
    promotion_manager: PromotionManager,
    candidate_manager: CandidateManager,
    slot_manager: SlotManager,
    tmp_path: Path,
) -> None:
    candidate_id = _make_candidate(candidate_manager, tmp_path)

    before = slot_manager.snapshot()
    result = promotion_manager.reject(candidate_id, reason="manual rejection")
    after = slot_manager.snapshot()

    assert result.status == PromotionStatus.DENIED
    assert candidate_manager.load_candidate(candidate_id).status == "rejected"
    assert before == after


def test_rollback_promotion_flips_slot_back_and_ends_probation(
    promotion_manager: PromotionManager,
    candidate_manager: CandidateManager,
    report_store: EvaluationReportStore,
    tmp_path: Path,
) -> None:
    candidate_id = _make_candidate(candidate_manager, tmp_path)
    _save_report(report_store, candidate_id, verdict="PROMOTE", score=0.95)

    promoted = promotion_manager.promote(candidate_id)
    assert promoted.status == PromotionStatus.PROMOTED

    result = promotion_manager.rollback_promotion(
        candidate_id, reason="failed probation"
    )

    assert result.status == PromotionStatus.ROLLED_BACK

    with pytest.raises(KeyError):
        promotion_manager.probation_monitor.check(candidate_id)


def test_force_bypasses_policy_for_manual_review_candidate(
    promotion_manager: PromotionManager,
    candidate_manager: CandidateManager,
    report_store: EvaluationReportStore,
    tmp_path: Path,
) -> None:
    candidate_id = _make_candidate(candidate_manager, tmp_path)
    _save_report(report_store, candidate_id, verdict="MANUAL_REVIEW", score=0.9)

    result = promotion_manager.promote(candidate_id, force=True)

    assert result.status == PromotionStatus.PROMOTED
    assert candidate_manager.load_candidate(candidate_id).status == "promoted"
