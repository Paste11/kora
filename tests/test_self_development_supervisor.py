"""Unit/integration tests for self_development.supervisor (SelfDevelopmentSupervisor)."""

from __future__ import annotations

from pathlib import Path

import pytest

from config.supervisor_config import EvaluationConfig, PromotionConfig
from core.audit_log import AuditLog
from evaluation.chat_benchmarks import ChatBenchmarkResult
from evaluation.evaluation_report import EvaluationReportStore
from evaluation.evaluator import EvaluationProducers, Evaluator
from evaluation.regression_suite import RegressionResult
from evaluation.test_runner import TestRunResult
from promotion.probation_monitor import ProbationMonitor
from promotion.promotion_manager import PromotionManager
from promotion.promotion_policy import PromotionPolicy
from promotion.slot_manager import SlotManager
from self_development.automatic_merge_system import AutomaticMergeSystem, MergeDecision
from self_development.automatic_patch_generator import AutomaticPatchGenerator
from self_development.candidate_manager import CandidateManager
from self_development.proposal import Proposal, ProposalRisk, ProposalStatus
from self_development.proposal_queue import ProposalQueue
from self_development.sandbox_test_runner import SandboxTestRunner
from self_development.supervisor import SelfDevelopmentSupervisor
from self_development.workspace_manager import WorkspaceManager


def _passing_test_result() -> TestRunResult:
    return TestRunResult(
        exit_code=0,
        passed=1,
        failed=0,
        errors=0,
        skipped=0,
        duration_seconds=0.1,
        timed_out=False,
        raw_output_path="output.txt",
        junit_xml_path="junit.xml",
    )


@pytest.fixture
def project_root(tmp_path: Path) -> Path:
    root = tmp_path / "project"
    module_dir = root / "sample_module"
    module_dir.mkdir(parents=True)
    (module_dir / "greeter.py").write_text(
        "def greet(name):\n    return f'Hello, {name}!'\n",
        encoding="utf-8",
    )
    (module_dir / "test_greeter.py").write_text(
        "from sample_module.greeter import greet\n\n\n"
        "def test_greet_returns_hello():\n"
        "    assert greet('Ella') == 'Hello, Ella!'\n",
        encoding="utf-8",
    )
    return root


@pytest.fixture
def audit_log(tmp_path: Path) -> AuditLog:
    return AuditLog(log_directory=tmp_path / "logs")


@pytest.fixture
def proposal_queue(tmp_path: Path, audit_log: AuditLog) -> ProposalQueue:
    return ProposalQueue(database_path=tmp_path / "proposals.db", audit_log=audit_log)


@pytest.fixture
def workspace_manager(project_root: Path, tmp_path: Path, audit_log: AuditLog) -> WorkspaceManager:
    return WorkspaceManager(
        project_root=project_root,
        workspace_root=tmp_path / "workspaces",
        database_path=tmp_path / "workspaces.db",
        audit_log=audit_log,
    )


@pytest.fixture
def candidate_manager(tmp_path: Path, audit_log: AuditLog) -> CandidateManager:
    return CandidateManager(
        candidate_root=tmp_path / "candidates",
        quarantine_root=tmp_path / "quarantine",
        database_path=tmp_path / "candidates.db",
        audit_log=audit_log,
    )


@pytest.fixture
def evaluator(tmp_path: Path, audit_log: AuditLog) -> Evaluator:
    producers = EvaluationProducers(
        run_tests=lambda candidate_id: _passing_test_result(),
        run_regressions=lambda candidate_id: [
            RegressionResult(name="boots", passed=True, message="ok", duration_seconds=0.01)
        ],
        run_chat_benchmarks=lambda candidate_id: [
            ChatBenchmarkResult(name="nonempty", passed=True, message="ok")
        ],
        run_benchmark_comparisons=lambda candidate_id: [],
        changed_files=lambda candidate_id: [],
    )

    return Evaluator(
        config=EvaluationConfig(),
        report_store=EvaluationReportStore(
            database_path=tmp_path / "reports.db",
            report_directory=tmp_path / "reports",
        ),
        audit_log=audit_log,
        producers=producers,
    )


@pytest.fixture
def promotion_manager(
    candidate_manager: CandidateManager,
    tmp_path: Path,
    audit_log: AuditLog,
    evaluator: Evaluator,
) -> PromotionManager:
    slot_manager = SlotManager(
        slot_root=tmp_path / "slots",
        database_path=tmp_path / "slots.db",
        audit_log=audit_log,
    )

    return PromotionManager(
        candidate_manager=candidate_manager,
        slot_manager=slot_manager,
        policy=PromotionPolicy(config=PromotionConfig()),
        probation_monitor=ProbationMonitor(audit_log=audit_log),
        evaluation_report_store=evaluator.report_store,
        audit_log=audit_log,
    )


@pytest.fixture
def supervisor(
    proposal_queue: ProposalQueue,
    workspace_manager: WorkspaceManager,
    candidate_manager: CandidateManager,
    evaluator: Evaluator,
    promotion_manager: PromotionManager,
    project_root: Path,
    audit_log: AuditLog,
) -> SelfDevelopmentSupervisor:
    return SelfDevelopmentSupervisor(
        proposal_queue=proposal_queue,
        workspace_manager=workspace_manager,
        candidate_manager=candidate_manager,
        evaluator=evaluator,
        promotion_manager=promotion_manager,
        sandbox_test_runner=SandboxTestRunner(),
        project_root=project_root,
        audit_log=audit_log,
    )


def _approved_proposal(
    proposal_queue: ProposalQueue,
    affected_files: list[str],
    risk: ProposalRisk = ProposalRisk.LOW,
) -> Proposal:
    proposal = Proposal.new(
        description="Improve greeter output",
        reason="Testing self-development loop",
        affected_files=affected_files,
        risk=risk,
        estimated_benefit="none",
        author="tester",
    )
    proposal_queue.add(proposal)
    proposal_queue.approve(proposal.proposal_id)
    return proposal


def test_no_approved_proposals_returns_unprocessed(
    supervisor: SelfDevelopmentSupervisor,
) -> None:
    result = supervisor.process_next_proposal()

    assert result.processed is False


def test_proposal_with_no_existing_files_stops_at_workspace_creation(
    supervisor: SelfDevelopmentSupervisor,
    proposal_queue: ProposalQueue,
) -> None:
    proposal = _approved_proposal(proposal_queue, ["sample_module/does_not_exist.py"])

    result = supervisor.process_next_proposal()

    assert result.stage == "workspace_creation"
    assert result.succeeded is False
    # Left approved, not rejected, since a human/future patch generator may fix it.
    assert proposal_queue.get(proposal.proposal_id).status == ProposalStatus.APPROVED


def test_proposal_with_broken_syntax_is_rejected_at_code_analysis(
    supervisor: SelfDevelopmentSupervisor,
    proposal_queue: ProposalQueue,
    project_root: Path,
) -> None:
    (project_root / "sample_module" / "broken.py").write_text(
        "def broken(:\n    pass\n", encoding="utf-8"
    )
    proposal = _approved_proposal(
        proposal_queue, ["sample_module/greeter.py", "sample_module/broken.py"]
    )

    result = supervisor.process_next_proposal()

    assert result.stage == "code_analysis"
    assert result.succeeded is False
    assert proposal_queue.get(proposal.proposal_id).status == ProposalStatus.REJECTED


def test_valid_proposal_is_promoted_end_to_end(
    supervisor: SelfDevelopmentSupervisor,
    proposal_queue: ProposalQueue,
) -> None:
    proposal = _approved_proposal(
        proposal_queue, ["sample_module/greeter.py", "sample_module/test_greeter.py"]
    )

    result = supervisor.process_next_proposal()

    assert result.processed is True
    assert result.stage == "promotion"
    assert result.succeeded is True
    assert proposal_queue.get(proposal.proposal_id).status == ProposalStatus.ARCHIVED


def test_processing_creates_a_candidate_record(
    supervisor: SelfDevelopmentSupervisor,
    proposal_queue: ProposalQueue,
    candidate_manager: CandidateManager,
) -> None:
    _approved_proposal(
        proposal_queue, ["sample_module/greeter.py", "sample_module/test_greeter.py"]
    )

    supervisor.process_next_proposal()

    candidates = candidate_manager.list_candidates()
    assert len(candidates) == 1
    assert candidates[0].status == "promoted"


def test_new_file_proposal_uses_patch_generator_before_workspace_creation(
    proposal_queue: ProposalQueue,
    workspace_manager: WorkspaceManager,
    candidate_manager: CandidateManager,
    evaluator: Evaluator,
    promotion_manager: PromotionManager,
    project_root: Path,
    audit_log: AuditLog,
) -> None:
    supervisor = SelfDevelopmentSupervisor(
        proposal_queue=proposal_queue,
        workspace_manager=workspace_manager,
        candidate_manager=candidate_manager,
        evaluator=evaluator,
        promotion_manager=promotion_manager,
        sandbox_test_runner=SandboxTestRunner(),
        patch_generator=AutomaticPatchGenerator(
            project_root=project_root,
            audit_log=audit_log,
        ),
        project_root=project_root,
        audit_log=audit_log,
    )
    proposal = _approved_proposal(proposal_queue, ["sample_module/generated_only.py"])

    result = supervisor.process_next_proposal()

    assert (project_root / "sample_module" / "generated_only.py").exists()
    assert result.stage != "workspace_creation"
    assert proposal_queue.get(proposal.proposal_id).status != ProposalStatus.APPROVED


def test_high_risk_proposal_is_held_for_manual_review_when_merge_system_enabled(
    proposal_queue: ProposalQueue,
    workspace_manager: WorkspaceManager,
    candidate_manager: CandidateManager,
    evaluator: Evaluator,
    promotion_manager: PromotionManager,
    project_root: Path,
    audit_log: AuditLog,
) -> None:
    supervisor = SelfDevelopmentSupervisor(
        proposal_queue=proposal_queue,
        workspace_manager=workspace_manager,
        candidate_manager=candidate_manager,
        evaluator=evaluator,
        promotion_manager=promotion_manager,
        sandbox_test_runner=SandboxTestRunner(),
        merge_system=AutomaticMergeSystem(),
        project_root=project_root,
        audit_log=audit_log,
    )
    proposal = _approved_proposal(
        proposal_queue,
        ["sample_module/greeter.py", "sample_module/test_greeter.py"],
        risk=ProposalRisk.HIGH,
    )

    result = supervisor.process_next_proposal()
    updated = proposal_queue.get(proposal.proposal_id)

    assert result.merge_outcome is not None
    assert result.merge_outcome.decision == MergeDecision.REQUIRE_MANUAL_APPROVAL
    assert updated.status == ProposalStatus.MANUAL_REVIEW
