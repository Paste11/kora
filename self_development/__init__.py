"""Kora's self-development infrastructure.

Purpose
-------
This package is the foundation for Kora eventually improving her own
source code safely. It does **not** implement autonomous code rewriting.
It implements the infrastructure that a future decision-making layer
will need in order to do that safely: isolated workspaces, frozen
candidate versions, reversible source patches, and a durable, auditable
queue of proposed changes.

Responsibilities
-----------------
- ``proposal.py`` / ``proposal_queue.py``: describe and durably track
  proposed self modifications, independent of whether any code has been
  written for them yet.
- ``workspace_manager.py``: create isolated, disposable copies of
  production files to experiment in, without ever touching production.
- ``automatic_patch_generator.py``: deterministically materialize
  proposal files that are missing on disk so supervision can proceed.
- ``patch_manager.py``: create, validate, apply, and reverse concrete
  source-code changes with hash-verified safety.
- ``candidate_manager.py``: freeze a finished experiment into a
  versioned candidate that can be promoted or rejected.
- ``automatic_merge_system.py``: apply deterministic merge gates after
  promotion/probation so high-risk changes still require manual
  approval.
- ``code_analysis.py``: fast, deterministic static analysis (syntax
  validity, protected-path awareness) of a proposal's affected files.
- ``sandbox_test_runner.py``: run a workspace's own test suite before
  committing to the cost of freezing it into a candidate.
- ``supervisor.py``: drive an approved proposal end to end through
  workspace creation, static analysis, sandbox testing, candidate
  freezing, evaluation, and promotion/rejection.

Workflow this infrastructure is designed to eventually support
-----------------------------------------------------------------
Observe -> Identify weakness -> Research -> Create proposal
    (``proposal_queue.add``)
  -> Generate candidate implementation
    (``workspace_manager.create_workspace`` + ``patch_manager``)
  -> Build isolated branch / candidate
    (``candidate_manager.create_candidate``)
  -> Run unit tests / integration tests / benchmarks (future work)
  -> Compare with current version (future work)
  -> Promote (``candidate_manager.promote_candidate``)
     or Rollback (``rollback.RollbackManager``, ``patch_manager.reverse_patch``)

Dependencies
------------
``core.audit_log.AuditLog`` (every subsystem logs every action) and
``rollback.RollbackManager`` (for guarded, reversible production
changes once a candidate is actually promoted).

Failure Modes
--------------
See each submodule's docstring for its specific failure modes. As a
package-level guarantee: nothing in this package modifies a production
file except ``patch_manager.apply_patch``, and only after an explicit,
hash-verified call.

Future Expansion
-----------------
- Richer patch generation that can synthesize meaningful code changes
  from proposal intent (current generator intentionally materializes
  deterministic baselines only).
"""

from self_development.candidate_manager import CandidateManager, CandidateRecord
from self_development.code_analysis import CodeAnalysisReport, CodeAnalyzer, FileAnalysis
from self_development.automatic_patch_generator import AutomaticPatchGenerator, MaterializedFile
from self_development.automatic_merge_system import AutomaticMergeSystem, MergeDecision, MergeOutcome
from self_development.patch_manager import PatchManager, PatchRecord
from self_development.proposal import Proposal, ProposalRisk, ProposalStatus
from self_development.proposal_queue import ProposalQueue
from self_development.sandbox_test_runner import SandboxTestRunner
from self_development.supervisor import SelfDevelopmentCycleResult, SelfDevelopmentSupervisor
from self_development.workspace_manager import WorkspaceManager, WorkspaceRecord

__all__ = [
    "CandidateManager",
    "CandidateRecord",
    "AutomaticPatchGenerator",
    "AutomaticMergeSystem",
    "MaterializedFile",
    "MergeDecision",
    "MergeOutcome",
    "CodeAnalysisReport",
    "CodeAnalyzer",
    "FileAnalysis",
    "PatchManager",
    "PatchRecord",
    "Proposal",
    "ProposalRisk",
    "ProposalStatus",
    "ProposalQueue",
    "SandboxTestRunner",
    "SelfDevelopmentCycleResult",
    "SelfDevelopmentSupervisor",
    "WorkspaceManager",
    "WorkspaceRecord",
]
