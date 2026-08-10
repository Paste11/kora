"""Promotion package: safely moving a candidate into production.

Purpose
-------
Once ``evaluation`` has reached a verdict on a candidate, something has
to actually carry out a promotion (or a rejection) without ever leaving
production in a broken or half-updated state. This package owns that:
a two-slot (blue/green) production layout with atomic-where-practical
switching, a deterministic AUTOMATIC/MANUAL/DENIED policy, post-
promotion probation monitoring, and the coordinator that ties all of it
together.

Responsibilities
-----------------
- Manage the two physical production slots and the atomic pointer
  naming which one is active (``slot_manager.py``).
- Decide whether a candidate may be promoted automatically, requires a
  human, or must be denied (``promotion_policy.py``).
- Track a promoted candidate's post-promotion probation window,
  independent of wall-clock waiting in tests (``probation_monitor.py``).
- Coordinate the full stage -> simulate -> switch -> verify ->
  rollback-if-needed workflow (``promotion_manager.py``).

Inputs
------
A candidate id plus its already-computed ``EvaluationReport``.

Outputs
-------
A ``PromotionResult`` describing what happened, and (for
promoted/rolled-back candidates) the resulting ``SlotSnapshot``.

Dependencies
------------
``evaluation.evaluation_report``, ``evaluation.evaluator``,
``self_development.candidate_manager``, ``supervisor.health_check``,
``core.audit_log``.

Failure Modes
--------------
See individual submodules.

Future Expansion
-----------------
- Multi-stage canary rollout instead of an immediate full slot switch.
"""

from promotion.probation_monitor import (
    ProbationCheckResult,
    ProbationMonitor,
    ProbationRecord,
    ProbationStatus,
)
from promotion.promotion_manager import (
    PromotionManager,
    PromotionResult,
    PromotionStatus,
)
from promotion.promotion_policy import (
    PromotionDecision,
    PromotionPolicy,
    PromotionPolicyResult,
)
from promotion.slot_manager import SlotManager, SlotSnapshot, SlotSwitchRecord

__all__ = [
    "ProbationCheckResult",
    "ProbationMonitor",
    "ProbationRecord",
    "ProbationStatus",
    "PromotionManager",
    "PromotionResult",
    "PromotionStatus",
    "PromotionDecision",
    "PromotionPolicy",
    "PromotionPolicyResult",
    "SlotManager",
    "SlotSnapshot",
    "SlotSwitchRecord",
]
