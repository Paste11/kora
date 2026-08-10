"""Backup, verification, and rollback infrastructure for Project Kora.

Purpose
-------
Before Kora changes anything important (configuration, code, model
weights, or her own source files during self-improvement), she must be
able to prove that the change can be undone. This module is the single
place that owns that guarantee.

Responsibilities
-----------------
- Create timestamped, checksum-verified backups of files or directories.
- Verify a backup's integrity on demand (detect silent corruption).
- Restore a backup back to its original location.
- Wrap an arbitrary modification in a guarded workflow that automatically
  rolls back if post-change verification fails.

Inputs
------
Paths to back up (files or directories) and, for guarded changes, a
callable that performs the modification plus a callable that verifies it.

Outputs
-------
``BackupRecord`` objects describing what was backed up, where, and
whether the backup has been verified.

Dependencies
------------
``core.audit_log.AuditLog`` for a permanent, append-only trail of every
backup, verification, restore, and rollback.

Failure Modes
--------------
- Source path does not exist -> ``FileNotFoundError`` raised before any
  backup is attempted.
- Checksum mismatch during verification -> backup is marked unverified
  and a ``RuntimeError`` is raised so callers cannot rely on a corrupt
  backup.
- Guarded change verification failure -> the modification is
  automatically rolled back and a ``RuntimeError`` is raised describing
  the failure.

Future Expansion
-----------------
- Retention policies (auto-pruning old backups after N generations).
- Remote/off-machine backup replication.
- Diff-based (incremental) backups instead of full copies.
"""

from rollback.manager import BackupRecord, RollbackManager

__all__ = ["BackupRecord", "RollbackManager"]
