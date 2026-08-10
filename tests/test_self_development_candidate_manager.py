"""Unit tests for self_development.candidate_manager.CandidateManager."""

from __future__ import annotations

from pathlib import Path

import pytest

from core.audit_log import AuditLog
from self_development.candidate_manager import CandidateManager


@pytest.fixture
def source_directory(tmp_path: Path) -> Path:
    source = tmp_path / "source"
    source.mkdir()
    (source / "module.py").write_text("value = 1\n", encoding="utf-8")
    return source


@pytest.fixture
def manager(tmp_path: Path) -> CandidateManager:
    audit = AuditLog(log_directory=tmp_path / "logs")
    instance = CandidateManager(
        candidate_root=tmp_path / "candidates",
        quarantine_root=tmp_path / "quarantine",
        database_path=tmp_path / "candidates.db",
        audit_log=audit,
    )
    yield instance
    instance.close()


def test_create_candidate_freezes_a_copy(
    manager: CandidateManager, source_directory: Path
) -> None:
    record = manager.create_candidate(
        name="memory-search-v2",
        source_directory=source_directory,
        reason="Faster search implementation.",
        parent_version="v1",
    )

    frozen_file = Path(record.candidate_directory) / "module.py"

    assert frozen_file.exists()
    assert frozen_file.read_text(encoding="utf-8") == "value = 1\n"
    assert record.status == "pending"
    assert record.version == 1


def test_create_candidate_missing_source_raises(
    manager: CandidateManager, tmp_path: Path
) -> None:
    with pytest.raises(FileNotFoundError):
        manager.create_candidate(
            name="broken",
            source_directory=tmp_path / "does_not_exist",
            reason="Should fail.",
            parent_version="v1",
        )


def test_candidate_is_isolated_from_further_source_changes(
    manager: CandidateManager, source_directory: Path
) -> None:
    record = manager.create_candidate(
        name="isolated",
        source_directory=source_directory,
        reason="Testing isolation.",
        parent_version="v1",
    )

    (source_directory / "module.py").write_text("value = 2\n", encoding="utf-8")

    frozen_file = Path(record.candidate_directory) / "module.py"
    assert frozen_file.read_text(encoding="utf-8") == "value = 1\n"


def test_version_increments_for_repeated_candidate_names(
    manager: CandidateManager, source_directory: Path
) -> None:
    first = manager.create_candidate(
        name="repeatable",
        source_directory=source_directory,
        reason="First.",
        parent_version="v1",
    )
    second = manager.create_candidate(
        name="repeatable",
        source_directory=source_directory,
        reason="Second.",
        parent_version="v1",
    )

    assert first.version == 1
    assert second.version == 2


def test_promote_candidate_transitions_status(
    manager: CandidateManager, source_directory: Path
) -> None:
    record = manager.create_candidate(
        name="promotable",
        source_directory=source_directory,
        reason="Should be promoted.",
        parent_version="v1",
    )

    promoted = manager.promote_candidate(record.candidate_id)

    assert promoted.status == "promoted"


def test_promote_non_pending_candidate_raises(
    manager: CandidateManager, source_directory: Path
) -> None:
    record = manager.create_candidate(
        name="already-promoted",
        source_directory=source_directory,
        reason="Testing.",
        parent_version="v1",
    )
    manager.promote_candidate(record.candidate_id)

    with pytest.raises(ValueError):
        manager.promote_candidate(record.candidate_id)


def test_reject_candidate_records_reason(
    manager: CandidateManager, source_directory: Path
) -> None:
    record = manager.create_candidate(
        name="rejectable",
        source_directory=source_directory,
        reason="Testing.",
        parent_version="v1",
    )

    rejected = manager.reject_candidate(
        record.candidate_id, reason="Benchmarks regressed."
    )

    assert rejected.status == "rejected"
    assert rejected.rejection_reason == "Benchmarks regressed."


def test_delete_candidate_moves_files_to_quarantine(
    manager: CandidateManager, source_directory: Path, tmp_path: Path
) -> None:
    record = manager.create_candidate(
        name="deletable",
        source_directory=source_directory,
        reason="Testing deletion.",
        parent_version="v1",
    )

    deleted = manager.delete_candidate(record.candidate_id)

    assert not Path(record.candidate_directory).exists()
    assert deleted.status == "deleted"
    assert deleted.quarantine_directory is not None
    assert Path(deleted.quarantine_directory, "module.py").exists()


def test_delete_candidate_twice_raises(
    manager: CandidateManager, source_directory: Path
) -> None:
    record = manager.create_candidate(
        name="double-delete",
        source_directory=source_directory,
        reason="Testing.",
        parent_version="v1",
    )
    manager.delete_candidate(record.candidate_id)

    with pytest.raises(ValueError):
        manager.delete_candidate(record.candidate_id)


def test_load_candidate_unknown_id_raises_key_error(manager: CandidateManager) -> None:
    with pytest.raises(KeyError):
        manager.load_candidate("does-not-exist")


def test_list_candidates_filters_by_status(
    manager: CandidateManager, source_directory: Path
) -> None:
    pending = manager.create_candidate(
        name="still-pending",
        source_directory=source_directory,
        reason="Testing.",
        parent_version="v1",
    )
    promoted = manager.create_candidate(
        name="will-be-promoted",
        source_directory=source_directory,
        reason="Testing.",
        parent_version="v1",
    )
    manager.promote_candidate(promoted.candidate_id)

    pending_only = manager.list_candidates(status="pending")

    assert [candidate.candidate_id for candidate in pending_only] == [
        pending.candidate_id
    ]
