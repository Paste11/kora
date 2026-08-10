"""Unit tests for supervisor.protected_paths."""

from __future__ import annotations

from pathlib import Path

from config.settings import PROJECT_ROOT
from supervisor.protected_paths import filter_protected_paths, is_protected_path


def test_protected_prefix_matches_relative_path() -> None:
    assert is_protected_path("supervisor/supervisor.py") is True


def test_protected_prefix_matches_directory_itself() -> None:
    assert is_protected_path("rollback") is True


def test_unprotected_relative_path_is_false() -> None:
    assert is_protected_path("brain/model.py") is False


def test_protected_prefix_matches_absolute_path_inside_project() -> None:
    absolute = PROJECT_ROOT / "security" / "permissions.py"
    assert is_protected_path(absolute) is True


def test_unprotected_absolute_path_inside_project_is_false() -> None:
    absolute = PROJECT_ROOT / "brain" / "model.py"
    assert is_protected_path(absolute) is False


def test_path_outside_project_fails_closed() -> None:
    outside = Path("C:/somewhere/else/file.py")
    assert is_protected_path(outside) is True


def test_filter_protected_paths_returns_only_protected_entries() -> None:
    paths = ["brain/model.py", "supervisor/supervisor.py", "rollback/manager.py"]

    protected = filter_protected_paths(paths)

    assert "brain/model.py" not in protected
    assert "supervisor/supervisor.py" in protected
    assert "rollback/manager.py" in protected
