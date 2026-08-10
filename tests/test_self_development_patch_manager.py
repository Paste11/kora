"""Unit tests for self_development.patch_manager.PatchManager."""

from __future__ import annotations

from pathlib import Path

import pytest

from core.audit_log import AuditLog
from self_development.patch_manager import PatchManager


@pytest.fixture
def manager(tmp_path: Path) -> PatchManager:
    audit = AuditLog(log_directory=tmp_path / "logs")
    instance = PatchManager(
        patch_root=tmp_path / "patches",
        database_path=tmp_path / "patches.db",
        audit_log=audit,
    )
    yield instance
    instance.close()


@pytest.fixture
def files(tmp_path: Path) -> tuple[Path, Path, Path]:
    original = tmp_path / "original.py"
    modified = tmp_path / "modified.py"
    target = tmp_path / "target.py"

    original.write_text("value = 1\n", encoding="utf-8")
    modified.write_text("value = 2\n", encoding="utf-8")
    target.write_text("value = 1\n", encoding="utf-8")

    return original, modified, target


def test_create_patch_writes_snapshots_and_diff(
    manager: PatchManager, files: tuple[Path, Path, Path]
) -> None:
    original, modified, target = files

    record = manager.create_patch(
        patch_name="bump-value",
        original_file=original,
        modified_file=modified,
        description="Bump the value constant.",
        target_path=target,
    )

    assert Path(record.before_snapshot_path).read_text(encoding="utf-8") == "value = 1\n"
    assert Path(record.after_snapshot_path).read_text(encoding="utf-8") == "value = 2\n"
    assert Path(record.diff_path).exists()
    assert record.status == "created"


def test_create_patch_missing_original_raises(
    manager: PatchManager, tmp_path: Path, files: tuple[Path, Path, Path]
) -> None:
    _, modified, target = files

    with pytest.raises(FileNotFoundError):
        manager.create_patch(
            patch_name="broken",
            original_file=tmp_path / "missing.py",
            modified_file=modified,
            description="Should fail.",
            target_path=target,
        )


def test_validate_patch_passes_when_target_matches_before_state(
    manager: PatchManager, files: tuple[Path, Path, Path]
) -> None:
    original, modified, target = files

    record = manager.create_patch(
        patch_name="validate-me",
        original_file=original,
        modified_file=modified,
        description="Testing validation.",
        target_path=target,
    )

    assert manager.validate_patch(record.patch_id) is True


def test_validate_patch_fails_when_target_was_modified(
    manager: PatchManager, files: tuple[Path, Path, Path]
) -> None:
    original, modified, target = files

    record = manager.create_patch(
        patch_name="drifted",
        original_file=original,
        modified_file=modified,
        description="Testing drift detection.",
        target_path=target,
    )

    target.write_text("value = 999\n", encoding="utf-8")

    with pytest.raises(RuntimeError):
        manager.validate_patch(record.patch_id)


def test_apply_patch_writes_after_content_to_target(
    manager: PatchManager, files: tuple[Path, Path, Path]
) -> None:
    original, modified, target = files

    record = manager.create_patch(
        patch_name="apply-me",
        original_file=original,
        modified_file=modified,
        description="Testing apply.",
        target_path=target,
    )

    applied = manager.apply_patch(record.patch_id)

    assert target.read_text(encoding="utf-8") == "value = 2\n"
    assert applied.status == "applied"


def test_apply_patch_twice_raises(
    manager: PatchManager, files: tuple[Path, Path, Path]
) -> None:
    original, modified, target = files

    record = manager.create_patch(
        patch_name="apply-twice",
        original_file=original,
        modified_file=modified,
        description="Testing double apply.",
        target_path=target,
    )
    manager.apply_patch(record.patch_id)

    with pytest.raises(ValueError):
        manager.apply_patch(record.patch_id)


def test_apply_patch_refuses_when_target_already_drifted(
    manager: PatchManager, files: tuple[Path, Path, Path]
) -> None:
    original, modified, target = files

    record = manager.create_patch(
        patch_name="drift-before-apply",
        original_file=original,
        modified_file=modified,
        description="Testing drift before apply.",
        target_path=target,
    )

    target.write_text("value = 42\n", encoding="utf-8")

    with pytest.raises(RuntimeError):
        manager.apply_patch(record.patch_id)

    # The target must be left untouched after a failed validation.
    assert target.read_text(encoding="utf-8") == "value = 42\n"


def test_reverse_patch_restores_before_content(
    manager: PatchManager, files: tuple[Path, Path, Path]
) -> None:
    original, modified, target = files

    record = manager.create_patch(
        patch_name="reverse-me",
        original_file=original,
        modified_file=modified,
        description="Testing reverse.",
        target_path=target,
    )
    manager.apply_patch(record.patch_id)

    reversed_record = manager.reverse_patch(record.patch_id)

    assert target.read_text(encoding="utf-8") == "value = 1\n"
    assert reversed_record.status == "reversed"


def test_reverse_patch_before_apply_raises(
    manager: PatchManager, files: tuple[Path, Path, Path]
) -> None:
    original, modified, target = files

    record = manager.create_patch(
        patch_name="premature-reverse",
        original_file=original,
        modified_file=modified,
        description="Testing premature reverse.",
        target_path=target,
    )

    with pytest.raises(ValueError):
        manager.reverse_patch(record.patch_id)


def test_get_patch_unknown_id_raises_key_error(manager: PatchManager) -> None:
    with pytest.raises(KeyError):
        manager.get_patch("does-not-exist")


def test_list_patches_filters_by_status(
    manager: PatchManager, files: tuple[Path, Path, Path]
) -> None:
    original, modified, target = files

    created = manager.create_patch(
        patch_name="still-created",
        original_file=original,
        modified_file=modified,
        description="Testing.",
        target_path=target,
    )

    other_target = target.parent / "other_target.py"
    other_target.write_text("value = 1\n", encoding="utf-8")
    applied = manager.create_patch(
        patch_name="will-be-applied",
        original_file=original,
        modified_file=modified,
        description="Testing.",
        target_path=other_target,
    )
    manager.apply_patch(applied.patch_id)

    created_only = manager.list_patches(status="created")

    assert [patch.patch_id for patch in created_only] == [created.patch_id]
