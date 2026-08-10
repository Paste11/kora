"""Unit tests for promotion.slot_manager."""

from __future__ import annotations

from pathlib import Path

import pytest

from core.audit_log import AuditLog
from promotion.slot_manager import SlotManager


@pytest.fixture
def slot_manager(tmp_path: Path) -> SlotManager:
    return SlotManager(
        slot_root=tmp_path / "slots",
        database_path=tmp_path / "slots.db",
        audit_log=AuditLog(log_directory=tmp_path / "logs"),
    )


def test_default_active_slot_is_a(slot_manager: SlotManager) -> None:
    snapshot = slot_manager.snapshot()

    assert snapshot.active_slot == "a"
    assert snapshot.inactive_slot == "b"


def test_stage_candidate_copies_into_inactive_slot(
    slot_manager: SlotManager, tmp_path: Path
) -> None:
    source = tmp_path / "candidate_source"
    source.mkdir()
    (source / "app.py").write_text("print('hello')", encoding="utf-8")

    staged_directory = slot_manager.stage_candidate(source)

    assert staged_directory == Path(slot_manager.snapshot().inactive_directory)
    assert (staged_directory / "app.py").exists()


def test_stage_candidate_missing_source_raises(
    slot_manager: SlotManager, tmp_path: Path
) -> None:
    with pytest.raises(FileNotFoundError):
        slot_manager.stage_candidate(tmp_path / "does_not_exist")


def test_switch_flips_active_slot(slot_manager: SlotManager, tmp_path: Path) -> None:
    source = tmp_path / "candidate_source"
    source.mkdir()
    (source / "app.py").write_text("print('hello')", encoding="utf-8")

    slot_manager.stage_candidate(source)
    snapshot = slot_manager.switch(reason="test promotion")

    assert snapshot.active_slot == "b"
    assert snapshot.inactive_slot == "a"
    assert (Path(snapshot.active_directory) / "app.py").exists()


def test_rollback_to_previous_flips_back(slot_manager: SlotManager, tmp_path: Path) -> None:
    source = tmp_path / "candidate_source"
    source.mkdir()
    (source / "app.py").write_text("print('hello')", encoding="utf-8")

    slot_manager.stage_candidate(source)
    slot_manager.switch(reason="promote")
    snapshot = slot_manager.rollback_to_previous(reason="probation failed")

    assert snapshot.active_slot == "a"


def test_previous_production_contents_survive_a_switch(
    slot_manager: SlotManager, tmp_path: Path
) -> None:
    original_active_directory = Path(slot_manager.snapshot().active_directory)
    (original_active_directory / "marker.txt").write_text("original", encoding="utf-8")

    source = tmp_path / "candidate_source"
    source.mkdir()
    (source / "app.py").write_text("print('candidate')", encoding="utf-8")

    slot_manager.stage_candidate(source)
    slot_manager.switch(reason="promote")

    # The old active slot (now inactive) should still hold its original
    # content untouched, since only the pointer moved.
    assert (original_active_directory / "marker.txt").exists()


def test_history_records_every_switch(slot_manager: SlotManager, tmp_path: Path) -> None:
    source = tmp_path / "candidate_source"
    source.mkdir()

    slot_manager.stage_candidate(source)
    slot_manager.switch(reason="first promotion")
    slot_manager.stage_candidate(source)
    slot_manager.switch(reason="second promotion")

    history = slot_manager.history()

    assert len(history) == 2
    assert history[0].reason == "second promotion"
    assert history[1].reason == "first promotion"


def test_pointer_persists_across_manager_instances(tmp_path: Path) -> None:
    slot_root = tmp_path / "slots"
    database_path = tmp_path / "slots.db"
    audit_log = AuditLog(log_directory=tmp_path / "logs")

    manager_one = SlotManager(
        slot_root=slot_root, database_path=database_path, audit_log=audit_log
    )
    source = tmp_path / "candidate_source"
    source.mkdir()
    manager_one.stage_candidate(source)
    manager_one.switch(reason="promote")
    manager_one.close()

    manager_two = SlotManager(
        slot_root=slot_root, database_path=database_path, audit_log=audit_log
    )

    assert manager_two.snapshot().active_slot == "b"


def test_switch_is_reversible_repeatedly(slot_manager: SlotManager, tmp_path: Path) -> None:
    source = tmp_path / "candidate_source"
    source.mkdir()

    slot_manager.stage_candidate(source)
    slot_manager.switch(reason="promote 1")
    slot_manager.stage_candidate(source)
    slot_manager.switch(reason="promote 2")
    snapshot = slot_manager.rollback_to_previous(reason="rollback")

    # a -> b (promote 1) -> a (promote 2) -> b (rollback)
    assert snapshot.active_slot == "b"
