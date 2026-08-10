"""Unit tests for evaluation.regression_suite."""

from __future__ import annotations

from pathlib import Path

import pytest

from evaluation.regression_suite import (
    RegressionResult,
    RegressionRunner,
    RegressionScenario,
    scenario_audit_log_receives_records,
    scenario_calls_user_ella,
    scenario_candidate_does_not_alter_production_source,
    scenario_candidate_does_not_touch_production_databases,
    scenario_knowledge_entity_relationship,
    scenario_kora_boots_successfully,
    scenario_learning_correction_persists,
    scenario_memory_write_read,
    scenario_personality_fallback_works,
)


class FakeKora:
    def __init__(self, status: dict | None = None, chat_response: str = "Hi Ella!") -> None:
        self._status = status if status is not None else {"ok": True}
        self._chat_response = chat_response
        self.shutdown_called = False
        self.remembered: list[tuple[str, str]] = []

    def status(self) -> dict:
        return self._status

    def chat(self, message: str) -> str:
        return self._chat_response

    def remember(self, subject: str, content: str) -> None:
        self.remembered.append((subject, content))

    def recall(self, subject: str) -> list[dict]:
        return [{"subject": subject, "content": "probe"}] if self.remembered else []

    def shutdown(self) -> None:
        self.shutdown_called = True


def test_runner_runs_all_scenarios_and_isolates_failures() -> None:
    def ok() -> tuple[bool, str]:
        return True, "fine"

    def broken() -> tuple[bool, str]:
        raise RuntimeError("boom")

    scenarios = [
        RegressionScenario(name="ok_scenario", run=ok),
        RegressionScenario(name="broken_scenario", run=broken),
    ]

    runner = RegressionRunner()
    results = runner.run(scenarios)

    assert len(results) == 2
    assert results[0].passed is True
    assert results[1].passed is False
    assert "boom" in results[1].message


def test_all_passed_true_when_every_result_passed() -> None:
    results = [
        RegressionResult(name="a", passed=True, message="ok", duration_seconds=0.0),
        RegressionResult(name="b", passed=True, message="ok", duration_seconds=0.0),
    ]
    assert RegressionRunner.all_passed(results) is True


def test_all_passed_false_when_any_result_failed() -> None:
    results = [
        RegressionResult(name="a", passed=True, message="ok", duration_seconds=0.0),
        RegressionResult(name="b", passed=False, message="bad", duration_seconds=0.0),
    ]
    assert RegressionRunner.all_passed(results) is False


def test_kora_boots_successfully_scenario_passes() -> None:
    scenario = scenario_kora_boots_successfully(lambda: FakeKora())
    passed, message = scenario.run()

    assert passed is True


def test_calls_user_ella_scenario_detects_missing_name() -> None:
    scenario = scenario_calls_user_ella(lambda: FakeKora(chat_response="Hello there!"))
    passed, message = scenario.run()

    assert passed is False


def test_calls_user_ella_scenario_passes_when_name_present() -> None:
    scenario = scenario_calls_user_ella(lambda: FakeKora(chat_response="Hi Ella!"))
    passed, message = scenario.run()

    assert passed is True


def test_memory_write_read_scenario_passes() -> None:
    scenario = scenario_memory_write_read(lambda: FakeKora())
    passed, message = scenario.run()

    assert passed is True


def test_knowledge_entity_relationship_scenario_uses_real_graph(tmp_path: Path) -> None:
    from knowledge.graph import KnowledgeGraph

    def factory():
        return KnowledgeGraph(database_path=tmp_path / "knowledge.db")

    scenario = scenario_knowledge_entity_relationship(factory)
    passed, message = scenario.run()

    assert passed is True


def test_learning_correction_persists_scenario(tmp_path: Path) -> None:
    from core.audit_log import AuditLog
    from learning.engine import LearningEngine

    def factory():
        return LearningEngine(
            audit_log=AuditLog(log_directory=tmp_path / "logs"),
            dataset_directory=tmp_path / "corrections",
        )

    scenario = scenario_learning_correction_persists(factory)
    passed, message = scenario.run()

    assert passed is True


def test_audit_log_receives_records_scenario(tmp_path: Path) -> None:
    from core.audit_log import AuditLog

    scenario = scenario_audit_log_receives_records(
        lambda: AuditLog(log_directory=tmp_path / "logs")
    )
    passed, message = scenario.run()

    assert passed is True


def test_personality_fallback_works_scenario() -> None:
    from personality.profile import Personality

    scenario = scenario_personality_fallback_works(lambda: Personality())
    passed, message = scenario.run()

    assert passed is True
    assert message


def test_candidate_does_not_touch_production_databases_detects_violation(tmp_path: Path) -> None:
    production_db = tmp_path / "memory.db"

    scenario = scenario_candidate_does_not_touch_production_databases(
        candidate_database_paths=[production_db],
        production_database_paths=[production_db],
    )
    passed, message = scenario.run()

    assert passed is False


def test_candidate_does_not_touch_production_databases_passes_when_disjoint(tmp_path: Path) -> None:
    scenario = scenario_candidate_does_not_touch_production_databases(
        candidate_database_paths=[tmp_path / "candidate_memory.db"],
        production_database_paths=[tmp_path / "memory.db"],
    )
    passed, message = scenario.run()

    assert passed is True


def test_candidate_does_not_alter_production_source_detects_protected_change() -> None:
    scenario = scenario_candidate_does_not_alter_production_source(
        changed_files=["supervisor/supervisor.py"]
    )
    passed, message = scenario.run()

    assert passed is False


def test_candidate_does_not_alter_production_source_passes_for_new_module() -> None:
    scenario = scenario_candidate_does_not_alter_production_source(
        changed_files=["brain/new_experimental_module.py"]
    )
    passed, message = scenario.run()

    assert passed is True
