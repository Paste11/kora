"""Recurring background checks Kora runs on her own.

Every check here is read-only. That is what lets them run unattended
under the AUTO tier without violating "confirm before acting": a check
that finds a problem *reports* it and lets Ella decide, it never fixes
it silently.
"""

from kora_os.routines.checks import (
    CheckResult,
    RoutineRunner,
    Severity,
    build_default_checks,
)

__all__ = ["CheckResult", "RoutineRunner", "Severity", "build_default_checks"]
