"""Unit tests for self_development.automatic_patch_generator."""

from __future__ import annotations

from pathlib import Path

import pytest

from core.audit_log import AuditLog
from self_development.automatic_patch_generator import AutomaticPatchGenerator
from self_development.proposal import Proposal, ProposalRisk


def _proposal(affected_files: list[str]) -> Proposal:
    return Proposal.new(
        description="Generate baseline files",
        reason="Allow supervision to continue for missing files",
        affected_files=affected_files,
        risk=ProposalRisk.LOW,
        estimated_benefit="Unblocks evaluation pipeline",
        author="tester",
    )


def test_materialize_missing_python_file_creates_baseline(tmp_path: Path) -> None:
    project_root = tmp_path / "project"
    project_root.mkdir()
    generator = AutomaticPatchGenerator(
        project_root=project_root,
        audit_log=AuditLog(log_directory=tmp_path / "logs"),
    )
    proposal = _proposal(["pkg/new_module.py"])

    created = generator.materialize_missing_files(proposal)

    target = project_root / "pkg" / "new_module.py"
    assert target.exists()
    assert len(created) == 1
    assert created[0].relative_path == "pkg/new_module.py"
    content = target.read_text(encoding="utf-8")
    assert "Auto-generated baseline module" in content
    assert "from __future__ import annotations" in content


def test_materialize_skips_existing_files(tmp_path: Path) -> None:
    project_root = tmp_path / "project"
    project_root.mkdir()
    target = project_root / "pkg" / "existing.py"
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text("value = 1\n", encoding="utf-8")

    generator = AutomaticPatchGenerator(
        project_root=project_root,
        audit_log=AuditLog(log_directory=tmp_path / "logs"),
    )
    proposal = _proposal(["pkg/existing.py"])

    created = generator.materialize_missing_files(proposal)

    assert created == []
    assert target.read_text(encoding="utf-8") == "value = 1\n"


def test_materialize_rejects_path_outside_project_root(tmp_path: Path) -> None:
    project_root = tmp_path / "project"
    project_root.mkdir()
    generator = AutomaticPatchGenerator(
        project_root=project_root,
        audit_log=AuditLog(log_directory=tmp_path / "logs"),
    )
    proposal = _proposal(["..\\outside.py"])

    with pytest.raises(ValueError):
        generator.materialize_missing_files(proposal)


def test_materialize_rejects_unsupported_extension(tmp_path: Path) -> None:
    project_root = tmp_path / "project"
    project_root.mkdir()
    generator = AutomaticPatchGenerator(
        project_root=project_root,
        audit_log=AuditLog(log_directory=tmp_path / "logs"),
    )
    proposal = _proposal(["binary.exe"])

    with pytest.raises(ValueError):
        generator.materialize_missing_files(proposal)
