"""Configuration objects for the supervisor/evaluation/promotion pipeline.

Purpose
-------
Every threshold used by the self-supervision pipeline (retry limits,
timeouts, minimum scores, probation duration, and so on) lives here, in
one place, as explicit dataclasses. Nothing in ``supervisor/``,
``evaluation/``, or ``promotion/`` should hardcode a magic number for
these concerns; they should accept one of these config objects
(constructed with sane defaults, or injected by a caller/test).

Responsibilities
-----------------
- Define every tunable threshold as a named, typed field with a
  documented default.
- Keep these objects trivially constructible so tests can override a
  single field without needing to know about every other one.

Inputs
------
None; these are plain configuration containers.

Outputs
-------
Frozen dataclass instances passed into supervisor/evaluation/promotion
components.

Dependencies
------------
None outside the standard library.

Failure Modes
--------------
None; construction only fails if a caller passes an invalid type,
which Python's normal type checking already surfaces.

Future Expansion
-----------------
- Loading overrides from a config file or environment variables once
  Kora has a stable settings-management story for this subsystem.
"""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass(frozen=True)
class ProcessConfig:
    """Thresholds for launching and supervising subprocesses."""

    startup_timeout_seconds: float = 60.0
    heartbeat_timeout_seconds: float = 30.0
    graceful_termination_timeout_seconds: float = 5.0
    poll_interval_seconds: float = 0.1


@dataclass(frozen=True)
class HealthCheckConfig:
    """Thresholds used by the health-check framework."""

    minimum_free_disk_space_gb: float = 5.0
    pytest_timeout_seconds: float = 300.0
    chat_prompt_timeout_seconds: float = 30.0


@dataclass(frozen=True)
class SupervisorConfig:
    """Thresholds owning the supervisor's own retry/restart behavior."""

    maximum_startup_retries: int = 2
    maximum_failures_in_window: int = 3
    failure_window_seconds: float = 600.0
    maximum_automatic_restarts_per_day: int = 2


@dataclass(frozen=True)
class EvaluationConfig:
    """Thresholds controlling how a candidate is evaluated."""

    minimum_evaluation_score: float = 0.75
    critical_benchmark_regression_ratio: float = 1.5
    """A candidate benchmark slower than baseline by this multiplier or
    more is treated as a critical performance regression."""

    manual_review_benchmark_regression_ratio: float = 1.2
    require_full_test_suite: bool = True
    candidate_test_timeout_seconds: float = 300.0
    candidate_startup_timeout_seconds: float = 60.0


@dataclass(frozen=True)
class ProbationConfig:
    """Thresholds controlling the post-promotion probation period."""

    probation_duration_seconds: float = 3600.0
    maximum_crash_count: int = 0
    maximum_restart_count: int = 1
    heartbeat_check_interval_seconds: float = 30.0


@dataclass(frozen=True)
class PromotionConfig:
    """Thresholds and policy knobs controlling candidate promotion."""

    minimum_evaluation_score: float = 0.75
    minimum_probation_duration_seconds: float = 3600.0
    maximum_allowed_crash_count: int = 0
    maximum_allowed_restart_count: int = 1
    require_rollback_verified: bool = True
    require_backup_verified: bool = True


@dataclass(frozen=True)
class CrashDetectorConfig:
    """Thresholds specifically governing crash/restart-loop detection."""

    maximum_startup_retries: int = 2
    maximum_failures_in_window: int = 3
    failure_window_seconds: float = 600.0
    startup_timeout_seconds: float = 60.0
    heartbeat_timeout_seconds: float = 30.0
    maximum_automatic_restarts_per_day: int = 2
