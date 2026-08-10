"""Unit tests for core.audit_log.AuditLog."""

from __future__ import annotations

import json
from pathlib import Path

from core.audit_log import AuditLog


def test_record_writes_jsonl_entry(tmp_path: Path) -> None:
    audit = AuditLog(log_directory=tmp_path)

    entry = audit.record(
        action="check_storage",
        status="completed",
        module="computer",
        details={"drive": "C:"},
    )

    assert entry["action"] == "check_storage"
    assert entry["status"] == "completed"
    assert entry["module"] == "computer"
    assert entry["risk"] == "low"
    assert entry["requires_approval"] is False
    assert entry["details"] == {"drive": "C:"}
    assert "timestamp" in entry

    assert audit.log_file.exists()

    lines = audit.log_file.read_text(encoding="utf-8").splitlines()
    assert len(lines) == 1
    assert json.loads(lines[0]) == entry


def test_record_supports_risk_and_approval_flags(tmp_path: Path) -> None:
    audit = AuditLog(log_directory=tmp_path)

    entry = audit.record(
        action="restart_computer",
        status="pending",
        module="devices",
        risk="high",
        requires_approval=True,
    )

    assert entry["risk"] == "high"
    assert entry["requires_approval"] is True
    assert entry["details"] == {}


def test_read_recent_returns_most_recent_entries_in_order(tmp_path: Path) -> None:
    audit = AuditLog(log_directory=tmp_path)

    for index in range(5):
        audit.record(
            action=f"action_{index}",
            status="completed",
            module="test",
        )

    recent = audit.read_recent(limit=3)

    assert len(recent) == 3
    assert [entry["action"] for entry in recent] == [
        "action_2",
        "action_3",
        "action_4",
    ]


def test_read_recent_returns_empty_list_when_no_log_file(tmp_path: Path) -> None:
    audit = AuditLog(log_directory=tmp_path)

    assert audit.read_recent() == []


def test_read_recent_skips_corrupted_lines(tmp_path: Path) -> None:
    audit = AuditLog(log_directory=tmp_path)

    audit.record(action="good_entry", status="completed", module="test")

    with audit.log_file.open("a", encoding="utf-8") as file:
        file.write("not valid json\n")

    recent = audit.read_recent(limit=10)

    assert len(recent) == 1
    assert recent[0]["action"] == "good_entry"
