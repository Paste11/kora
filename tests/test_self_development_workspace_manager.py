"""Unit tests for self_development.workspace_manager.WorkspaceManager."""

from __future__ import annotations

from pathlib import Path

import pytest

from core.audit_log import AuditLog
from self_development.workspace_manager import WorkspaceManager


@pytest.fixture
def fake_project(tmp_path: Path) -> Path:
    project_root = tmp_path / "project"
    (project_root / "memory").mkdir(parents=True)
    (project_root / "memory" / "database.py").write_text(
        "print('hello')\n", encoding="utf-8"
    )
    (project_root / "README.md").write_text("# Project\n", encoding="utf-8")
    return project_root


@pytest.fixture
def manager(tmp_path: Path, fake_project: Path) -> WorkspaceManager:
    audit = AuditLog(log_directory=tmp_path / "logs")
    instance = WorkspaceManager(
        project_root=fake_project,
        workspace_root=tmp_path / "workspaces",
        database_path=tmp_path / "workspaces.db",
        audit_log=audit,
    )
    yield instance
    instance.close()


def test_create_workspace_copies_requested_files(
    manager: WorkspaceManager, fake_project: Path
) -> None:
    record = manager.create_workspace(
        name="memory-refactor",
        include_paths=[fake_project / "memory"],
        reason="Experimenting with a faster search index.",
    )

    copied_file = Path(record.workspace_directory) / "memory" / "database.py"

    assert copied_file.exists()
    assert copied_file.read_text(encoding="utf-8") == "print('hello')\n"
    assert record.status == "active"
    assert record.version == 1


def test_create_workspace_does_not_touch_production_files(
    manager: WorkspaceManager, fake_project: Path
) -> None:
    original = fake_project / "memory" / "database.py"
    original_content = original.read_text(encoding="utf-8")

    record = manager.create_workspace(
        name="memory-refactor",
        include_paths=[fake_project / "memory"],
        reason="Testing isolation.",
    )

    copied_file = Path(record.workspace_directory) / "memory" / "database.py"
    copied_file.write_text("print('modified')\n", encoding="utf-8")

    assert original.read_text(encoding="utf-8") == original_content


def test_create_workspace_missing_path_raises(
    manager: WorkspaceManager, fake_project: Path
) -> None:
    with pytest.raises(FileNotFoundError):
        manager.create_workspace(
            name="broken",
            include_paths=[fake_project / "does_not_exist"],
            reason="Should fail.",
        )


def test_create_workspace_rejects_path_outside_project_root(
    manager: WorkspaceManager, tmp_path: Path
) -> None:
    outside_file = tmp_path / "outside.txt"
    outside_file.write_text("nope", encoding="utf-8")

    with pytest.raises(ValueError):
        manager.create_workspace(
            name="escape-attempt",
            include_paths=[outside_file],
            reason="Should be rejected.",
        )


def test_version_increments_for_repeated_workspace_names(
    manager: WorkspaceManager, fake_project: Path
) -> None:
    first = manager.create_workspace(
        name="repeatable",
        include_paths=[fake_project / "README.md"],
        reason="First attempt.",
    )
    second = manager.create_workspace(
        name="repeatable",
        include_paths=[fake_project / "README.md"],
        reason="Second attempt.",
    )

    assert first.version == 1
    assert second.version == 2


def test_get_workspace_unknown_id_raises_key_error(manager: WorkspaceManager) -> None:
    with pytest.raises(KeyError):
        manager.get_workspace("does-not-exist")


def test_list_workspaces_returns_all_by_default(
    manager: WorkspaceManager, fake_project: Path
) -> None:
    manager.create_workspace(
        name="one",
        include_paths=[fake_project / "README.md"],
        reason="First.",
    )
    manager.create_workspace(
        name="two",
        include_paths=[fake_project / "README.md"],
        reason="Second.",
    )

    assert len(manager.list_workspaces()) == 2


def test_cleanup_workspace_removes_files_but_keeps_metadata(
    manager: WorkspaceManager, fake_project: Path
) -> None:
    record = manager.create_workspace(
        name="temporary",
        include_paths=[fake_project / "README.md"],
        reason="Short lived.",
    )

    cleaned = manager.cleanup_workspace(record.workspace_id)

    assert not Path(record.workspace_directory).exists()
    assert cleaned.status == "cleaned"
    assert manager.get_workspace(record.workspace_id).status == "cleaned"
