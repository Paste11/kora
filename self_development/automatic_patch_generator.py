"""Deterministically materialize missing proposal files inside project root.

Purpose
-------
The self-development supervisor can evaluate only files that exist on disk.
This module provides a deterministic, auditable bridge for proposals that
reference files not created yet: it materializes those files under the project
root using strict, extension-aware templates.

This is intentionally not an LLM code writer. It only creates safe baseline
files so proposals can continue through workspace creation, analysis, sandbox
tests, evaluation, and promotion.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from config.settings import PROJECT_ROOT
from core.audit_log import AuditLog
from self_development.proposal import Proposal


@dataclass
class MaterializedFile:
    """A file that was created for a proposal."""

    relative_path: str
    absolute_path: str
    created: bool


class AutomaticPatchGenerator:
    """Creates missing proposal files using deterministic templates."""

    def __init__(
        self,
        project_root: Path = PROJECT_ROOT,
        audit_log: AuditLog | None = None,
    ) -> None:
        self.project_root = Path(project_root).resolve()
        self.audit = audit_log or AuditLog()

    def materialize_missing_files(self, proposal: Proposal) -> list[MaterializedFile]:
        """Create any missing files named by ``proposal.affected_files``.

        Returns records for files that were newly created. Existing files are
        left untouched.
        """

        created_files: list[MaterializedFile] = []

        for relative_path in proposal.affected_files:
            target = (self.project_root / relative_path).resolve()
            self._ensure_within_project_root(target)

            if target.exists():
                continue

            content = self._template_for_path(relative_path=relative_path, proposal=proposal)
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_text(content, encoding="utf-8")

            created_files.append(
                MaterializedFile(
                    relative_path=relative_path,
                    absolute_path=str(target),
                    created=True,
                )
            )

        self.audit.record(
            action="materialize_missing_proposal_files",
            status="completed",
            module="self_development.automatic_patch_generator",
            details={
                "proposal_id": proposal.proposal_id,
                "created_files": [record.relative_path for record in created_files],
                "created_count": len(created_files),
            },
        )

        return created_files

    def _ensure_within_project_root(self, target: Path) -> None:
        if self.project_root not in target.parents and target != self.project_root:
            raise ValueError(f"Refusing to materialize file outside project root: {target}")

    @staticmethod
    def _template_for_path(relative_path: str, proposal: Proposal) -> str:
        path = Path(relative_path)
        suffix = path.suffix.lower()

        if suffix == ".py":
            sanitized_description = proposal.description.strip().replace('"""', "'")
            return (
                f'"""Auto-generated baseline module for proposal: {sanitized_description}."""\n'
                "from __future__ import annotations\n\n"
            )

        if suffix in {".md", ".txt"}:
            return (
                f"# Auto-generated baseline for proposal: {proposal.description.strip()}\n\n"
                f"Reason: {proposal.reason.strip()}\n"
            )

        if suffix == ".json":
            return "{\n  \"generated_for_proposal\": true\n}\n"

        if suffix in {".yml", ".yaml"}:
            return "generated_for_proposal: true\n"

        raise ValueError(
            f"Unsupported file type for automatic materialization: '{relative_path}'. "
            "Supported suffixes: .py, .md, .txt, .json, .yml, .yaml"
        )
