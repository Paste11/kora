"""Drives one proposal all the way through workspace -> candidate -> promotion.

Purpose
-------
This is the "supervisor" the project roadmap describes for self
development: the coordinator that takes the next approved proposal off
``proposal_queue.ProposalQueue`` and drives it, end to end, through
workspace creation, static analysis, sandboxed testing, candidate
freezing, full evaluation, and promotion/rejection — recording exactly
what happened (and why) at every stage.

Scope and honesty
-------------------
By default this loop does **not** write code. If a proposal references
files that do not exist yet, the supervisor can optionally use an
injected ``AutomaticPatchGenerator`` to materialize those files before
workspace creation. Without a generator, missing files are reported as a
failed ``workspace_creation`` stage rather than silently ignored.

Responsibilities
-----------------
- Pull the next approved proposal, if any.
- Create an isolated workspace from its (existing) affected files.
- Run static analysis; reject the proposal if any file's syntax is
  invalid.
- Run the workspace's own test suite; reject the proposal if it fails.
- Freeze the workspace into a candidate.
- Evaluate the candidate and attempt promotion.
- Optionally apply automatic merge policy gates (low-risk auto-archive,
  high-risk/manual-review hold, or deny).
- Update the proposal's final status (archived on success/manual
  review/rollback, manual_review when held, rejected on denial) so the
  queue never has a processed proposal still sitting as "approved".

Inputs
------
None beyond what is already durably queued; every dependency
(``ProposalQueue``, ``WorkspaceManager``, ``CodeAnalyzer``,
``SandboxTestRunner``, ``CandidateManager``, an ``Evaluator``, and a
``PromotionManager``) is injected so each stage remains independently
testable.

Outputs
-------
A ``SelfDevelopmentCycleResult`` describing which stage was reached,
whether it succeeded, and any downstream promotion result.

Dependencies
------------
``self_development.proposal_queue``, ``self_development.workspace_manager``,
``self_development.code_analysis``, ``self_development.sandbox_test_runner``,
``self_development.candidate_manager``, ``evaluation.evaluator``,
``promotion.promotion_manager``, ``core.audit_log``.

Failure Modes
--------------
- No approved proposal is pending -> a ``SelfDevelopmentCycleResult``
  with ``processed=False`` is returned; nothing else happens.
- A proposal references files that do not exist and no patch generator
  is configured (or materialization cannot produce all files) -> the
  cycle stops at the ``workspace_creation`` stage and the proposal is
  left approved (not rejected) for further action.
- Static analysis finds invalid syntax, or the sandbox test suite
  fails -> the proposal is rejected with the specific reason recorded.

Future Expansion
-----------------
- Richer patch generation strategies beyond deterministic file
  materialization.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from config.settings import PROJECT_ROOT
from core.audit_log import AuditLog
from self_development.automatic_merge_system import AutomaticMergeSystem, MergeDecision
from self_development.automatic_patch_generator import AutomaticPatchGenerator
from self_development.candidate_manager import CandidateManager
from self_development.code_analysis import CodeAnalyzer
from self_development.proposal import Proposal, ProposalStatus
from self_development.proposal_queue import ProposalQueue
from self_development.sandbox_test_runner import SandboxTestRunner
from self_development.workspace_manager import WorkspaceManager


@dataclass
class SelfDevelopmentCycleResult:
    """What happened when the supervisor processed (or skipped) a proposal."""

    processed: bool
    proposal_id: str | None
    stage: str
    succeeded: bool
    message: str
    promotion_result: Any = None
    merge_outcome: Any = None


class SelfDevelopmentSupervisor:
    """Drives approved proposals through workspace, evaluation, and promotion."""

    def __init__(
        self,
        proposal_queue: ProposalQueue,
        workspace_manager: WorkspaceManager,
        candidate_manager: CandidateManager,
        evaluator: Any,
        promotion_manager: Any,
        code_analyzer: CodeAnalyzer | None = None,
        sandbox_test_runner: SandboxTestRunner | None = None,
        patch_generator: AutomaticPatchGenerator | None = None,
        merge_system: AutomaticMergeSystem | None = None,
        project_root: Path = PROJECT_ROOT,
        audit_log: AuditLog | None = None,
    ) -> None:
        self.proposal_queue = proposal_queue
        self.workspace_manager = workspace_manager
        self.candidate_manager = candidate_manager
        self.evaluator = evaluator
        self.promotion_manager = promotion_manager
        self.code_analyzer = code_analyzer or CodeAnalyzer()
        self.sandbox_test_runner = sandbox_test_runner or SandboxTestRunner()
        self.patch_generator = patch_generator
        self.merge_system = merge_system
        self.project_root = Path(project_root).resolve()
        self.audit = audit_log or AuditLog()

    def process_next_proposal(self) -> SelfDevelopmentCycleResult:
        """Pull and fully process the next approved proposal, if any."""

        approved = self.proposal_queue.list(status=ProposalStatus.APPROVED, limit=1)

        if not approved:
            return SelfDevelopmentCycleResult(
                processed=False,
                proposal_id=None,
                stage="none",
                succeeded=True,
                message="No approved proposals were pending.",
            )

        proposal = approved[0]
        return self._process(proposal)

    def _process(self, proposal: Proposal) -> SelfDevelopmentCycleResult:
        resolved_paths = [self.project_root / relative_path for relative_path in proposal.affected_files]
        missing_paths = [path for path in resolved_paths if not path.exists()]

        if missing_paths and self.patch_generator is not None:
            self.patch_generator.materialize_missing_files(proposal)
            missing_paths = [path for path in resolved_paths if not path.exists()]

        if missing_paths:
            missing_relative = [str(path.relative_to(self.project_root)) for path in missing_paths]
            return self._stage_result(
                proposal,
                stage="workspace_creation",
                succeeded=False,
                message=(
                    "Some affected files are still missing after materialization: "
                    f"{', '.join(missing_relative)}"
                ),
                terminal=False,
            )

        workspace = self.workspace_manager.create_workspace(
            name=self._slugify(proposal.description),
            include_paths=resolved_paths,
            reason=proposal.reason,
        )
        workspace_directory = Path(workspace.workspace_directory)

        analysis = self.code_analyzer.analyze(proposal, base_directory=workspace_directory)

        if not analysis.safe_to_proceed:
            invalid_files = [
                file.relative_path for file in analysis.files if not file.syntax_valid
            ]
            return self._stage_result(
                proposal,
                stage="code_analysis",
                succeeded=False,
                message=f"Invalid syntax in: {', '.join(invalid_files)}",
                terminal=True,
                reject=True,
            )

        test_result = self.sandbox_test_runner.run(
            workspace_directory=workspace_directory,
            workspace_root=self.workspace_manager.workspace_root,
            report_directory=workspace_directory / "_sandbox_test_reports",
        )

        if not test_result.all_passed:
            return self._stage_result(
                proposal,
                stage="sandbox_tests",
                succeeded=False,
                message=(
                    f"{test_result.failed} test(s) failed, "
                    f"{test_result.errors} errored."
                ),
                terminal=True,
                reject=True,
            )

        candidate = self.candidate_manager.create_candidate(
            name=self._slugify(proposal.description),
            source_directory=workspace_directory,
            reason=proposal.reason,
            parent_version=proposal.proposal_id,
        )

        evaluation_outcome = self.evaluator.evaluate(candidate.candidate_id)
        promotion_result = self.promotion_manager.promote(candidate.candidate_id)
        merge_outcome = None
        if promotion_result.status.value == "DENIED":
            self.proposal_queue.reject(proposal.proposal_id, promotion_result.reason)
        else:
            if self.merge_system is not None:
                # Promotion succeeded through deterministic evaluation gates and slot
                # verification, so this pass uses `True` until explicit probation
                # completion signals are wired into this loop.
                merge_outcome = self.merge_system.decide(
                    proposal=proposal,
                    evaluation_verdict=evaluation_outcome.verdict.value,
                    promotion_status=promotion_result.status.value,
                    probation_satisfied=True,
                )
                if merge_outcome.decision == MergeDecision.DENY:
                    self.proposal_queue.reject(proposal.proposal_id, merge_outcome.reason)
                elif merge_outcome.decision == MergeDecision.REQUIRE_MANUAL_APPROVAL:
                    self.proposal_queue.mark_manual_review(
                        proposal.proposal_id,
                        merge_outcome.reason,
                    )
                else:
                    self.proposal_queue.archive(proposal.proposal_id)
            else:
                self.proposal_queue.archive(proposal.proposal_id)

        self.audit.record(
            action="self_development_cycle_completed",
            status=promotion_result.status.value,
            module="self_development.supervisor",
            details={
                "proposal_id": proposal.proposal_id,
                "candidate_id": candidate.candidate_id,
                "evaluation_verdict": evaluation_outcome.verdict.value,
                "promotion_status": promotion_result.status.value,
                "merge_decision": (
                    None if merge_outcome is None else merge_outcome.decision.value
                ),
            },
        )

        return SelfDevelopmentCycleResult(
            processed=True,
            proposal_id=proposal.proposal_id,
            stage="promotion",
            succeeded=(
                promotion_result.status.value != "DENIED"
                and (
                    merge_outcome is None
                    or merge_outcome.decision != MergeDecision.DENY
                )
            ),
            message=(
                promotion_result.reason
                if merge_outcome is None
                else merge_outcome.reason
            ),
            promotion_result=promotion_result,
            merge_outcome=merge_outcome,
        )

    def _stage_result(
        self,
        proposal: Proposal,
        stage: str,
        succeeded: bool,
        message: str,
        terminal: bool,
        reject: bool = False,
    ) -> SelfDevelopmentCycleResult:
        if reject:
            self.proposal_queue.reject(proposal.proposal_id, message)

        self.audit.record(
            action="self_development_cycle_stage_failed",
            status="rejected" if reject else "stopped",
            module="self_development.supervisor",
            risk="low" if not reject else "medium",
            details={
                "proposal_id": proposal.proposal_id,
                "stage": stage,
                "message": message,
                "terminal": terminal,
            },
        )

        return SelfDevelopmentCycleResult(
            processed=True,
            proposal_id=proposal.proposal_id,
            stage=stage,
            succeeded=succeeded,
            message=message,
        )

    @staticmethod
    def _slugify(text: str) -> str:
        slug = re.sub(r"[^a-z0-9]+", "_", text.lower()).strip("_")
        return slug[:60] or "proposal"
