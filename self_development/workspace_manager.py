"""Isolated, disposable development workspaces for self-development.

Purpose
-------
Kora must never modify production source files directly while
experimenting with a change. A workspace is an isolated copy of just
the files a proposal needs, living entirely under ``sandbox/workspaces``.
Work happens there; production is only ever touched later, deliberately,
through the rollback-guarded workflow.

Responsibilities
-----------------
- Copy only the requested files/directories out of the production tree
  into a fresh, uniquely named workspace directory.
- Track workspace metadata (what was copied, why, when, and which
  version number this is for a given workspace name) durably in SQLite.
- Support cleaning up a workspace's files on disk while preserving its
  metadata row forever, so history is never lost.

Inputs
------
A workspace name, the reason it is being created, and the list of
production paths (files or directories) it needs a copy of.

Outputs
-------
``WorkspaceRecord`` instances describing where the copy lives on disk
and what it contains.

Dependencies
------------
``core.audit_log.AuditLog`` for an audit trail of every workspace
created or cleaned up.

Failure Modes
--------------
- A requested include path does not exist -> ``FileNotFoundError``
  before anything is copied.
- A requested include path resolves outside ``project_root`` -> raises
  ``ValueError`` (workspaces may only ever contain copies of this
  project's own files).
- Requesting an unknown workspace id -> ``KeyError``.

Future Expansion
-----------------
- Automatic workspace expiry after N days of inactivity.
- Workspace diffing (compare a workspace back against production).
"""

from __future__ import annotations

import json
import shutil
import sqlite3
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Sequence
from uuid import uuid4

from config.settings import PROJECT_ROOT, WORKSPACE_DATABASE_FILE, WORKSPACE_DIRECTORY
from core.audit_log import AuditLog


@dataclass
class WorkspaceRecord:
    """Metadata describing one isolated development workspace."""

    workspace_id: str
    name: str
    version: int
    reason: str
    created_at: str
    project_root: str
    included_paths: list[str]
    workspace_directory: str
    status: str


class WorkspaceManager:
    """Creates and tracks isolated copies of production source files."""

    def __init__(
        self,
        project_root: Path = PROJECT_ROOT,
        workspace_root: Path = WORKSPACE_DIRECTORY,
        database_path: Path = WORKSPACE_DATABASE_FILE,
        audit_log: AuditLog | None = None,
    ) -> None:
        self.project_root = Path(project_root).resolve()
        self.workspace_root = Path(workspace_root)
        self.workspace_root.mkdir(parents=True, exist_ok=True)

        self.database_path = Path(database_path)
        self.database_path.parent.mkdir(parents=True, exist_ok=True)

        self.connection = sqlite3.connect(self.database_path)
        self.connection.row_factory = sqlite3.Row

        self.audit = audit_log or AuditLog()

        self._create_tables()

    def _create_tables(self) -> None:
        self.connection.execute(
            """
            CREATE TABLE IF NOT EXISTS workspaces (
                workspace_id TEXT PRIMARY KEY,
                name TEXT NOT NULL,
                version INTEGER NOT NULL,
                reason TEXT NOT NULL,
                created_at TEXT NOT NULL,
                project_root TEXT NOT NULL,
                included_paths TEXT NOT NULL,
                workspace_directory TEXT NOT NULL,
                status TEXT NOT NULL
            )
            """
        )

        self.connection.execute(
            """
            CREATE INDEX IF NOT EXISTS idx_workspaces_name
            ON workspaces(name)
            """
        )

        self.connection.commit()

    def create_workspace(
        self,
        name: str,
        include_paths: Sequence[Path],
        reason: str,
    ) -> WorkspaceRecord:
        """Copy ``include_paths`` into a brand new isolated workspace."""

        resolved_paths = [Path(path).resolve() for path in include_paths]

        for path in resolved_paths:
            if not path.exists():
                raise FileNotFoundError(
                    f"Cannot include a path that does not exist: {path}"
                )

            if self.project_root not in path.parents and path != self.project_root:
                raise ValueError(
                    f"Refusing to include a path outside the project root: {path}"
                )

        workspace_id = f"{datetime.now().strftime('%Y%m%d_%H%M%S_%f')}_{uuid4().hex[:8]}"
        workspace_dir = self.workspace_root / workspace_id
        workspace_dir.mkdir(parents=True, exist_ok=False)

        for source_path in resolved_paths:
            relative = source_path.relative_to(self.project_root)
            destination = workspace_dir / relative

            if source_path.is_dir():
                shutil.copytree(source_path, destination)
            else:
                destination.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(source_path, destination)

        version = self._next_version(name)

        record = WorkspaceRecord(
            workspace_id=workspace_id,
            name=name,
            version=version,
            reason=reason,
            created_at=datetime.now().isoformat(timespec="microseconds"),
            project_root=str(self.project_root),
            included_paths=[str(path) for path in resolved_paths],
            workspace_directory=str(workspace_dir),
            status="active",
        )

        self._insert(record)

        self.audit.record(
            action="create_workspace",
            status="completed",
            module="self_development",
            details={
                "workspace_id": workspace_id,
                "name": name,
                "version": version,
                "reason": reason,
                "included_paths": record.included_paths,
            },
        )

        return record

    def _next_version(self, name: str) -> int:
        row = self.connection.execute(
            "SELECT COUNT(*) AS count FROM workspaces WHERE name = ?",
            (name,),
        ).fetchone()

        return int(row["count"]) + 1

    def _insert(self, record: WorkspaceRecord) -> None:
        self.connection.execute(
            """
            INSERT INTO workspaces (
                workspace_id, name, version, reason, created_at,
                project_root, included_paths, workspace_directory, status
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                record.workspace_id,
                record.name,
                record.version,
                record.reason,
                record.created_at,
                record.project_root,
                json.dumps(record.included_paths),
                record.workspace_directory,
                record.status,
            ),
        )
        self.connection.commit()

    def get_workspace(self, workspace_id: str) -> WorkspaceRecord:
        row = self.connection.execute(
            "SELECT * FROM workspaces WHERE workspace_id = ?",
            (workspace_id,),
        ).fetchone()

        if row is None:
            raise KeyError(f"Unknown workspace: {workspace_id}")

        return self._row_to_record(row)

    def list_workspaces(self, status: str | None = None) -> list[WorkspaceRecord]:
        if status is None:
            rows = self.connection.execute(
                "SELECT * FROM workspaces ORDER BY created_at DESC"
            ).fetchall()
        else:
            rows = self.connection.execute(
                "SELECT * FROM workspaces WHERE status = ? ORDER BY created_at DESC",
                (status,),
            ).fetchall()

        return [self._row_to_record(row) for row in rows]

    def cleanup_workspace(self, workspace_id: str) -> WorkspaceRecord:
        """Delete a workspace's files on disk but keep its metadata forever."""

        record = self.get_workspace(workspace_id)
        workspace_dir = Path(record.workspace_directory)

        if workspace_dir.exists():
            shutil.rmtree(workspace_dir)

        self.connection.execute(
            "UPDATE workspaces SET status = 'cleaned' WHERE workspace_id = ?",
            (workspace_id,),
        )
        self.connection.commit()

        self.audit.record(
            action="cleanup_workspace",
            status="completed",
            module="self_development",
            details={"workspace_id": workspace_id},
        )

        return self.get_workspace(workspace_id)

    def close(self) -> None:
        self.connection.close()

    @staticmethod
    def _row_to_record(row: sqlite3.Row) -> WorkspaceRecord:
        data: dict[str, Any] = dict(row)
        data["included_paths"] = json.loads(data["included_paths"])
        return WorkspaceRecord(**data)
