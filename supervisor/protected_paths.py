"""Protected-path policy shared by the evaluator and promotion policy.

Purpose
-------
Some parts of Project Kora are load-bearing for safety itself: the
supervisor that decides whether to trust a candidate, the rollback
system that undoes a bad change, and the security/permission
configuration. If a candidate patch touches any of those, an automatic
promotion must never happen, no matter how good its test results look.

Responsibilities
-----------------
- Define the canonical list of protected path prefixes.
- Provide a single function, ``is_protected_path``, that both the
  evaluator (``evaluation/evaluator.py``) and the promotion policy
  (``promotion/promotion_policy.py``) call, so the rule can never
  drift between the two call sites.

Inputs
------
A path (relative to the project root, or absolute) representing a file
a candidate proposes to change.

Outputs
-------
A boolean: whether that path falls under protection.

Dependencies
------------
``config.settings.PROTECTED_PATH_PREFIXES`` and
``config.settings.PROJECT_ROOT``.

Failure Modes
--------------
None; this module only does path-prefix comparison.

Future Expansion
-----------------
- Per-file (not just per-directory) protection rules.
- Allow-listing specific files within an otherwise-protected directory.
"""

from __future__ import annotations

from pathlib import Path, PurePosixPath

from config.settings import PROJECT_ROOT, PROTECTED_PATH_PREFIXES


def _normalize(path: str | Path) -> PurePosixPath | None:
    """Return ``path`` as a project-root-relative, forward-slash path.

    Returns ``None`` if ``path`` is absolute and resolves to somewhere
    outside ``PROJECT_ROOT`` entirely. Callers must treat ``None`` as
    "protected" (fail closed) since a path we cannot place inside the
    project cannot be proven safe.
    """

    candidate = Path(path)

    if candidate.is_absolute():
        try:
            candidate = candidate.resolve().relative_to(PROJECT_ROOT.resolve())
        except ValueError:
            # Outside the project entirely; we cannot reason about it.
            return None

    return PurePosixPath(str(candidate).replace("\\", "/"))


def is_protected_path(path: str | Path) -> bool:
    """Return True if ``path`` falls under a protected directory.

    Fails closed: a path that cannot be resolved to somewhere inside
    the project is treated as protected, since an evaluator or
    promotion policy that let such a path through automatically would
    be defeating the point of this check.
    """

    normalized = _normalize(path)

    if normalized is None:
        return True

    for prefix in PROTECTED_PATH_PREFIXES:
        prefix_path = PurePosixPath(prefix)

        if normalized == prefix_path or prefix_path in normalized.parents:
            return True

    return False


def filter_protected_paths(paths: list[str | Path]) -> list[str]:
    """Return the subset of ``paths`` that are protected, as strings."""

    return [str(path) for path in paths if is_protected_path(path)]
