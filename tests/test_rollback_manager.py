"""Unit tests for rollback.manager.RollbackManager."""

from __future__ import annotations

from pathlib import Path

import pytest

from core.audit_log import AuditLog
from rollback.manager import RollbackManager


@pytest.fixture
def manager(tmp_path: Path) -> RollbackManager:
    audit = AuditLog(log_directory=tmp_path / "logs")
    return RollbackManager(
        backup_root=tmp_path / "backups",
        audit_log=audit,
    )


@pytest.fixture
def sample_file(tmp_path: Path) -> Path:
    file_path = tmp_path / "config.txt"
    file_path.write_text("setting=1\n", encoding="utf-8")
    return file_path


@pytest.fixture
def sample_directory(tmp_path: Path) -> Path:
    directory = tmp_path / "module"
    directory.mkdir()
    (directory / "a.py").write_text("a = 1\n", encoding="utf-8")
    (directory / "b.py").write_text("b = 2\n", encoding="utf-8")
    return directory


def test_create_backup_copies_a_file(
    manager: RollbackManager, sample_file: Path
) -> None:
    record = manager.create_backup(label="config-backup", paths=[sample_file])

    assert record.verified is False
    assert len(record.manifest) == 1


def test_create_backup_missing_path_raises(
    manager: RollbackManager, tmp_path: Path
) -> None:
    with pytest.raises(FileNotFoundError):
        manager.create_backup(label="broken", paths=[tmp_path / "missing.txt"])


def test_create_backup_copies_a_directory(
    manager: RollbackManager, sample_directory: Path
) -> None:
    record = manager.create_backup(label="module-backup", paths=[sample_directory])

    assert len(record.manifest) == 2


def test_verify_backup_succeeds_when_untouched(
    manager: RollbackManager, sample_file: Path
) -> None:
    record = manager.create_backup(label="verify-me", paths=[sample_file])

    assert manager.verify_backup(record.backup_id) is True


def test_verify_backup_detects_corruption(
    manager: RollbackManager, sample_file: Path
) -> None:
    record = manager.create_backup(label="corrupt-me", paths=[sample_file])

    backup_dir = Path(record.backup_directory)
    backed_up_file = next(backup_dir.rglob("config.txt"))
    backed_up_file.write_text("tampered\n", encoding="utf-8")

    with pytest.raises(RuntimeError):
        manager.verify_backup(record.backup_id)


def test_restore_writes_original_file_content_back(
    manager: RollbackManager, sample_file: Path
) -> None:
    record = manager.create_backup(label="restore-me", paths=[sample_file])

    sample_file.write_text("setting=999\n", encoding="utf-8")
    manager.restore(record.backup_id)

    assert sample_file.read_text(encoding="utf-8") == "setting=1\n"


def test_restore_recreates_a_deleted_directory(
    manager: RollbackManager, sample_directory: Path
) -> None:
    import shutil

    record = manager.create_backup(label="restore-dir", paths=[sample_directory])

    shutil.rmtree(sample_directory)
    manager.restore(record.backup_id)

    assert (sample_directory / "a.py").read_text(encoding="utf-8") == "a = 1\n"
    assert (sample_directory / "b.py").read_text(encoding="utf-8") == "b = 2\n"


def test_list_backups_returns_newest_first(
    manager: RollbackManager, sample_file: Path
) -> None:
    first = manager.create_backup(label="first", paths=[sample_file])
    second = manager.create_backup(label="second", paths=[sample_file])

    backups = manager.list_backups()

    assert backups[0].backup_id == second.backup_id
    assert backups[1].backup_id == first.backup_id


def test_guarded_change_returns_result_on_success(
    manager: RollbackManager, sample_file: Path
) -> None:
    def modify() -> str:
        sample_file.write_text("setting=2\n", encoding="utf-8")
        return "done"

    def verify() -> bool:
        return sample_file.read_text(encoding="utf-8") == "setting=2\n"

    result = manager.guarded_change(
        label="safe-change",
        paths=[sample_file],
        modify=modify,
        verify=verify,
    )

    assert result == "done"
    assert sample_file.read_text(encoding="utf-8") == "setting=2\n"


def test_guarded_change_rolls_back_on_failed_verification(
    manager: RollbackManager, sample_file: Path
) -> None:
    def modify() -> str:
        sample_file.write_text("setting=broken\n", encoding="utf-8")
        return "done"

    def verify() -> bool:
        return False

    with pytest.raises(RuntimeError):
        manager.guarded_change(
            label="unsafe-change",
            paths=[sample_file],
            modify=modify,
            verify=verify,
        )

    assert sample_file.read_text(encoding="utf-8") == "setting=1\n"


def test_guarded_change_rolls_back_on_exception(
    manager: RollbackManager, sample_file: Path
) -> None:
    def modify() -> str:
        sample_file.write_text("setting=broken\n", encoding="utf-8")
        raise RuntimeError("something went wrong mid-change")

    def verify() -> bool:
        return True

    with pytest.raises(RuntimeError):
        manager.guarded_change(
            label="exploding-change",
            paths=[sample_file],
            modify=modify,
            verify=verify,
        )

    assert sample_file.read_text(encoding="utf-8") == "setting=1\n"


def test_records_persist_across_manager_instances(
    tmp_path: Path, sample_file: Path
) -> None:
    audit = AuditLog(log_directory=tmp_path / "logs")
    backup_root = tmp_path / "backups"

    first_manager = RollbackManager(backup_root=backup_root, audit_log=audit)
    record = first_manager.create_backup(label="persisted", paths=[sample_file])

    second_manager = RollbackManager(backup_root=backup_root, audit_log=audit)

    assert second_manager.verify_backup(record.backup_id) is True
