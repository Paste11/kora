"""Sanity check that running the supervisor/evaluation/promotion test suite
never creates or modifies any of Project Kora's real production data
directories (all fixtures in this suite are required to use ``tmp_path``).
"""

from __future__ import annotations

from pathlib import Path

from config.settings import (
    CANDIDATE_DATABASE_FILE,
    EVALUATION_REPORT_DATABASE_FILE,
    PATCH_DATABASE_FILE,
    PROPOSAL_DATABASE_FILE,
    SANDBOX_DIRECTORY,
    SLOT_DATABASE_FILE,
    SUPERVISOR_STATE_DATABASE_FILE,
    WORKSPACE_DATABASE_FILE,
)

_PRODUCTION_DATABASE_PATHS: tuple[Path, ...] = (
    PROPOSAL_DATABASE_FILE,
    WORKSPACE_DATABASE_FILE,
    CANDIDATE_DATABASE_FILE,
    PATCH_DATABASE_FILE,
    SUPERVISOR_STATE_DATABASE_FILE,
    EVALUATION_REPORT_DATABASE_FILE,
    SLOT_DATABASE_FILE,
)


def test_production_supervision_databases_are_not_created_by_the_test_suite() -> None:
    """None of these database files should exist from running tests.

    Every supervisor/evaluation/promotion/self_development test fixture in
    this project constructs its managers with ``tmp_path``-scoped roots, so
    none of them should ever create a real production database under the
    repository. If this test fails, some fixture has started writing to a
    production path instead of an isolated temporary one.
    """
    for path in _PRODUCTION_DATABASE_PATHS:
        assert not path.exists(), f"Production database was unexpectedly created: {path}"


def test_production_sandbox_directory_stays_empty_of_real_artifacts() -> None:
    """The real ``sandbox/`` directory may only ever contain its placeholder.

    Only a checked-in ``.gitkeep`` is allowed; any workspace, candidate, or
    slot subdirectory appearing here would mean a test wrote to production
    instead of a temporary root.
    """
    if not SANDBOX_DIRECTORY.exists():
        return

    entries = {entry.name for entry in SANDBOX_DIRECTORY.iterdir()}
    assert entries <= {".gitkeep"}, f"Unexpected production sandbox contents: {entries}"
