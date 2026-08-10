from __future__ import annotations

import hashlib
import json
import shutil
from dataclasses import asdict, dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any, Callable, Sequence
from uuid import uuid4

from config.settings import BACKUP_DIRECTORY
from core.audit_log import AuditLog


def _sha256_of_file(path: Path) -> str:
    """Return the hex SHA-256 checksum of a single file's contents."""

    digest = hashlib.sha256()

    with path.open("rb") as file:
        for chunk in iter(lambda: file.read(65536), b""):
            digest.update(chunk)

    return digest.hexdigest()


@dataclass
class BackupItem:
    """A single file or directory captured inside a backup."""

    index: int
    original_path: str
    is_directory: bool
    backup_subpath: str


@dataclass
class BackupRecord:
    """Metadata describing one point-in-time backup."""

    backup_id: str
    label: str
    created_at: str
    backup_directory: str
    items: list[BackupItem] = field(default_factory=list)
    manifest: dict[str, str] = field(default_factory=dict)
    verified: bool = False

    def to_json(self) -> dict[str, Any]:
        data = asdict(self)
        return data

    @classmethod
    def from_json(cls, data: dict[str, Any]) -> "BackupRecord":
        items = [BackupItem(**item) for item in data.get("items", [])]
        return cls(
            backup_id=data["backup_id"],
            label=data["label"],
            created_at=data["created_at"],
            backup_directory=data["backup_directory"],
            items=items,
            manifest=data.get("manifest", {}),
            verified=data.get("verified", False),
        )


class RollbackManager:
    """Creates, verifies, and restores backups of important paths.

    This class is the single point through which Kora guarantees that
    any important modification (to configuration, code, or data) can be
    undone. It never deletes a previous backup on its own; callers are
    responsible for any future retention/pruning policy.
    """

    RECORD_FILE_NAME = "backup_record.json"

    def __init__(
        self,
        backup_root: Path = BACKUP_DIRECTORY,
        audit_log: AuditLog | None = None,
    ) -> None:
        self.backup_root = Path(backup_root)
        self.backup_root.mkdir(parents=True, exist_ok=True)

        self.audit = audit_log or AuditLog()

        self._records: dict[str, BackupRecord] = {}
        self._load_existing_records()

    def _load_existing_records(self) -> None:
        for candidate_dir in self.backup_root.iterdir():
            if not candidate_dir.is_dir():
                continue

            record_file = candidate_dir / self.RECORD_FILE_NAME

            if not record_file.exists():
                continue

            try:
                data = json.loads(record_file.read_text(encoding="utf-8"))
                record = BackupRecord.from_json(data)
            except (json.JSONDecodeError, KeyError):
                continue

            self._records[record.backup_id] = record

    def _save_record(self, record: BackupRecord) -> None:
        backup_dir = Path(record.backup_directory)
        record_file = backup_dir / self.RECORD_FILE_NAME
        record_file.write_text(
            json.dumps(record.to_json(), indent=2),
            encoding="utf-8",
        )

    def create_backup(
        self,
        label: str,
        paths: Sequence[Path],
    ) -> BackupRecord:
        """Copy every path in ``paths`` into a new timestamped backup."""

        resolved_paths = [Path(path).resolve() for path in paths]

        for path in resolved_paths:
            if not path.exists():
                raise FileNotFoundError(
                    f"Cannot back up a path that does not exist: {path}"
                )

        backup_id = (
            f"{datetime.now().strftime('%Y%m%d_%H%M%S_%f')}_{uuid4().hex[:8]}"
        )
        backup_dir = self.backup_root / backup_id
        backup_dir.mkdir(parents=True, exist_ok=False)

        items: list[BackupItem] = []
        manifest: dict[str, str] = {}

        for index, source_path in enumerate(resolved_paths):
            item_dir = backup_dir / f"item_{index}"
            item_dir.mkdir(parents=True, exist_ok=True)
            destination = item_dir / source_path.name

            if source_path.is_dir():
                shutil.copytree(source_path, destination)

                for copied_file in destination.rglob("*"):
                    if copied_file.is_file():
                        relative = copied_file.relative_to(backup_dir)
                        manifest[str(relative)] = _sha256_of_file(copied_file)
            else:
                shutil.copy2(source_path, destination)
                relative = destination.relative_to(backup_dir)
                manifest[str(relative)] = _sha256_of_file(destination)

            items.append(
                BackupItem(
                    index=index,
                    original_path=str(source_path),
                    is_directory=source_path.is_dir(),
                    backup_subpath=f"item_{index}",
                )
            )

        record = BackupRecord(
            backup_id=backup_id,
            label=label,
            created_at=datetime.now().isoformat(timespec="microseconds"),
            backup_directory=str(backup_dir),
            items=items,
            manifest=manifest,
            verified=False,
        )

        self._save_record(record)
        self._records[backup_id] = record

        self.audit.record(
            action="create_backup",
            status="completed",
            module="rollback",
            details={
                "backup_id": backup_id,
                "label": label,
                "paths": [str(path) for path in resolved_paths],
                "file_count": len(manifest),
            },
        )

        return record

    def verify_backup(self, backup_id: str) -> bool:
        """Recompute checksums for a backup and confirm nothing is corrupt."""

        record = self._get_record(backup_id)
        backup_dir = Path(record.backup_directory)

        mismatches: list[str] = []

        for relative_path, expected_checksum in record.manifest.items():
            file_path = backup_dir / relative_path

            if not file_path.exists():
                mismatches.append(relative_path)
                continue

            actual_checksum = _sha256_of_file(file_path)

            if actual_checksum != expected_checksum:
                mismatches.append(relative_path)

        record.verified = not mismatches
        self._save_record(record)

        self.audit.record(
            action="verify_backup",
            status="completed" if record.verified else "failed",
            module="rollback",
            risk="high" if mismatches else "low",
            details={
                "backup_id": backup_id,
                "mismatched_files": mismatches,
            },
        )

        if mismatches:
            raise RuntimeError(
                f"Backup '{backup_id}' failed verification. "
                f"Corrupt or missing files: {mismatches}"
            )

        return True

    def restore(self, backup_id: str) -> None:
        """Restore every item in a backup back to its original path."""

        record = self._get_record(backup_id)
        self.verify_backup(backup_id)

        backup_dir = Path(record.backup_directory)

        for item in record.items:
            source_in_backup = (
                backup_dir / item.backup_subpath / Path(item.original_path).name
            )
            target = Path(item.original_path)

            if item.is_directory:
                if target.exists():
                    shutil.rmtree(target)

                shutil.copytree(source_in_backup, target)
            else:
                target.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(source_in_backup, target)

        self.audit.record(
            action="restore_backup",
            status="completed",
            module="rollback",
            risk="high",
            details={
                "backup_id": backup_id,
                "label": record.label,
                "restored_paths": [item.original_path for item in record.items],
            },
        )

    def list_backups(self) -> list[BackupRecord]:
        return sorted(
            self._records.values(),
            key=lambda record: record.created_at,
            reverse=True,
        )

    def _get_record(self, backup_id: str) -> BackupRecord:
        try:
            return self._records[backup_id]
        except KeyError as error:
            raise KeyError(f"Unknown backup: {backup_id}") from error

    def guarded_change(
        self,
        label: str,
        paths: Sequence[Path],
        modify: Callable[[], Any],
        verify: Callable[[], bool],
    ) -> Any:
        """Perform a modification with an automatic safety net.

        Implements the mandatory workflow from the Project Kora charter:
        backup -> verify backup -> execute -> verify result -> rollback
        automatically if verification fails. Every step is audited.
        """

        record = self.create_backup(label=label, paths=paths)
        self.verify_backup(record.backup_id)

        self.audit.record(
            action="begin_guarded_change",
            status="running",
            module="rollback",
            details={"backup_id": record.backup_id, "label": label},
        )

        try:
            result = modify()

            if not verify():
                raise RuntimeError(
                    f"Post-change verification failed for '{label}'."
                )

            self.audit.record(
                action="guarded_change",
                status="completed",
                module="rollback",
                details={"backup_id": record.backup_id, "label": label},
            )

            return result

        except Exception as error:
            self.audit.record(
                action="guarded_change",
                status="failed",
                module="rollback",
                risk="high",
                details={
                    "backup_id": record.backup_id,
                    "label": label,
                    "error": str(error),
                },
            )

            self.restore(record.backup_id)

            self.audit.record(
                action="rollback",
                status="completed",
                module="rollback",
                risk="high",
                details={"backup_id": record.backup_id, "label": label},
            )

            raise RuntimeError(
                f"Guarded change '{label}' failed and was rolled back: {error}"
            ) from error
