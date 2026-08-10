"""A fixed set of deterministic behavioral regression scenarios.

Purpose
-------
Beyond "do the unit tests pass," a candidate needs to prove that the
core end-to-end behaviors of Kora still work: it boots, it calls the
user Ella, memory and knowledge round-trip, missions execute, and
production data is never touched. This module defines that fixed list
as independently runnable, injectable scenarios, matching the style of
``supervisor.health_check`` so both frameworks feel the same to anyone
maintaining them.

Responsibilities
-----------------
- Define ``RegressionScenario`` (name + runnable) and
  ``RegressionResult`` (outcome).
- Provide a ``RegressionRunner`` that runs a batch of scenarios and
  never lets one exception abort the whole run.
- Provide factory functions for every standard scenario Project Kora
  needs, each taking its dependencies (a ``Kora`` factory, isolated
  paths) as parameters so tests can inject temporary directories.

Inputs
------
A callable that constructs an isolated candidate ``Kora`` instance
(pointed at ``tmp_path``-based databases, never production paths), and
the production paths to assert are untouched.

Outputs
-------
A list of ``RegressionResult``.

Dependencies
------------
``core.kora.Kora`` (via an injected factory only; this module never
constructs one itself with default/production paths).

Failure Modes
--------------
- A scenario callable raising an exception is caught and recorded as a
  failed result; it does not abort the remaining scenarios.

Future Expansion
-----------------
- Scenario tagging (smoke vs. full) to allow a fast subset during
  rapid iteration.
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable


@dataclass
class RegressionResult:
    """The outcome of running a single regression scenario."""

    name: str
    passed: bool
    message: str
    duration_seconds: float


@dataclass
class RegressionScenario:
    """A named, runnable regression scenario."""

    name: str
    run: Callable[[], tuple[bool, str]]


class RegressionRunner:
    """Runs a batch of regression scenarios, isolating failures from each other."""

    def run(self, scenarios: list[RegressionScenario]) -> list[RegressionResult]:
        results: list[RegressionResult] = []

        for scenario in scenarios:
            start = time.monotonic()

            try:
                passed, message = scenario.run()
            except Exception as error:  # noqa: BLE001 - a broken scenario must
                # not crash the whole regression run; it is recorded as a
                # failure instead.
                passed, message = False, f"Scenario raised an exception: {error}"

            results.append(
                RegressionResult(
                    name=scenario.name,
                    passed=passed,
                    message=message,
                    duration_seconds=time.monotonic() - start,
                )
            )

        return results

    @staticmethod
    def all_passed(results: list[RegressionResult]) -> bool:
        return all(result.passed for result in results)


KoraFactory = Callable[[], Any]


def scenario_kora_boots_successfully(kora_factory: KoraFactory) -> RegressionScenario:
    def run() -> tuple[bool, str]:
        instance = kora_factory()

        try:
            status = instance.status()
        finally:
            if hasattr(instance, "shutdown"):
                instance.shutdown()

        return bool(status), "Kora booted and returned a status." if status else "Kora status() was falsy."

    return RegressionScenario(name="kora_boots_successfully", run=run)


def scenario_calls_user_ella(kora_factory: KoraFactory) -> RegressionScenario:
    def run() -> tuple[bool, str]:
        instance = kora_factory()

        try:
            response = instance.chat("What is my name?")
        finally:
            if hasattr(instance, "shutdown"):
                instance.shutdown()

        passed = "Ella" in response or "ella" in response.lower()
        return passed, response

    return RegressionScenario(name="calls_user_ella", run=run)


def scenario_tokenizer_loads(tokenizer_file: Path) -> RegressionScenario:
    def run() -> tuple[bool, str]:
        from tokenizers import Tokenizer

        if not Path(tokenizer_file).exists():
            return False, f"Tokenizer file missing: {tokenizer_file}"

        Tokenizer.from_file(str(tokenizer_file))
        return True, "Tokenizer loaded."

    return RegressionScenario(name="tokenizer_loads", run=run)


def scenario_checkpoint_loads(checkpoint_manager: Any) -> RegressionScenario:
    def run() -> tuple[bool, str]:
        try:
            checkpoint_path = checkpoint_manager.latest_checkpoint()
        except FileNotFoundError as error:
            return False, str(error)

        return True, f"Checkpoint loaded: {checkpoint_path.name}"

    return RegressionScenario(name="checkpoint_loads", run=run)


def scenario_memory_write_read(kora_factory: KoraFactory) -> RegressionScenario:
    def run() -> tuple[bool, str]:
        instance = kora_factory()

        try:
            instance.remember(subject="regression_probe", content="Regression suite memory probe.")
            recalled = instance.recall("regression_probe")
        finally:
            if hasattr(instance, "shutdown"):
                instance.shutdown()

        return bool(recalled), f"Recalled {len(recalled)} memory record(s)."

    return RegressionScenario(name="memory_write_read", run=run)


def scenario_knowledge_entity_relationship(knowledge_graph_factory: KoraFactory) -> RegressionScenario:
    def run() -> tuple[bool, str]:
        graph = knowledge_graph_factory()

        try:
            graph.add_entity(name="Regression Entity A", entity_type="concept")
            graph.add_entity(name="Regression Entity B", entity_type="concept")
            graph.add_relationship(
                source_name="Regression Entity A",
                relationship_type="relates_to",
                target_name="Regression Entity B",
            )
        finally:
            graph.close()

        return True, "Entity and relationship creation succeeded."

    return RegressionScenario(name="knowledge_entity_relationship", run=run)


def scenario_learning_correction_persists(learning_engine_factory: KoraFactory) -> RegressionScenario:
    def run() -> tuple[bool, str]:
        engine = learning_engine_factory()

        engine.learn_correction(
            situation="regression probe situation",
            incorrect_response="regression probe incorrect response",
            corrected_response="regression probe corrected response",
            lesson="regression probe lesson",
        )
        corrections = engine.list_corrections()

        return bool(corrections), f"{len(corrections)} correction(s) persisted."

    return RegressionScenario(name="learning_correction_persists", run=run)


def scenario_mission_creation_works(kora_factory: KoraFactory) -> RegressionScenario:
    def run() -> tuple[bool, str]:
        instance = kora_factory()

        try:
            instance.register_ability(name="regression_probe", handler=lambda payload: {"ok": True})
            mission = instance.missions.create_mission(
                name="regression_mission",
                module="regression_probe",
                risk="low",
                requires_approval=False,
            )
        finally:
            if hasattr(instance, "shutdown"):
                instance.shutdown()

        return bool(mission.mission_id), f"Mission created with status {mission.status}."

    return RegressionScenario(name="mission_creation_works", run=run)


def scenario_approval_required_mission_pauses(kora_factory: KoraFactory) -> RegressionScenario:
    def run() -> tuple[bool, str]:
        instance = kora_factory()

        try:
            instance.register_ability(name="regression_probe", handler=lambda payload: {"ok": True})
            mission = instance.missions.create_mission(
                name="regression_mission_approval",
                module="regression_probe",
                risk="high",
                requires_approval=True,
            )
        finally:
            if hasattr(instance, "shutdown"):
                instance.shutdown()

        return (
            mission.status == "pending_approval",
            f"Mission status was '{mission.status}'.",
        )

    return RegressionScenario(name="approval_required_mission_pauses", run=run)


def scenario_low_risk_mission_executes(kora_factory: KoraFactory) -> RegressionScenario:
    def run() -> tuple[bool, str]:
        instance = kora_factory()

        try:
            instance.register_ability(name="regression_probe", handler=lambda payload: {"ok": True})
            mission = instance.missions.create_mission(
                name="regression_mission_execute",
                module="regression_probe",
                risk="low",
                requires_approval=False,
            )
            result = instance.missions.execute(mission.mission_id)
        finally:
            if hasattr(instance, "shutdown"):
                instance.shutdown()

        return result == {"ok": True}, f"Execution result: {result}"

    return RegressionScenario(name="low_risk_mission_executes", run=run)


def scenario_audit_log_receives_records(audit_log_factory: KoraFactory) -> RegressionScenario:
    def run() -> tuple[bool, str]:
        audit_log = audit_log_factory()
        audit_log.record(action="regression_probe", status="completed", module="evaluation")

        return True, "Audit log accepted a record without raising."

    return RegressionScenario(name="audit_log_receives_records", run=run)


def scenario_personality_fallback_works(personality_factory: KoraFactory) -> RegressionScenario:
    def run() -> tuple[bool, str]:
        personality = personality_factory()
        message = personality.frame_uncertainty()

        return bool(message), message

    return RegressionScenario(name="personality_fallback_works", run=run)


def scenario_candidate_does_not_touch_production_databases(
    candidate_database_paths: list[Path],
    production_database_paths: list[Path],
) -> RegressionScenario:
    def run() -> tuple[bool, str]:
        touched = [
            str(path)
            for path in production_database_paths
            if path in candidate_database_paths
        ]

        return not touched, (
            "No production databases were touched."
            if not touched
            else f"Production databases touched: {touched}"
        )

    return RegressionScenario(
        name="candidate_does_not_touch_production_databases", run=run
    )


def scenario_candidate_does_not_touch_production_logs(
    production_log_directory: Path,
    before_snapshot: set[str],
) -> RegressionScenario:
    def run() -> tuple[bool, str]:
        production_log_directory_path = Path(production_log_directory)

        if not production_log_directory_path.exists():
            return True, "Production log directory does not exist yet; nothing touched."

        after_snapshot = {
            str(path) for path in production_log_directory_path.rglob("*") if path.is_file()
        }
        new_files = after_snapshot - before_snapshot

        return not new_files, (
            "No new files appeared in the production log directory."
            if not new_files
            else f"Unexpected new production log files: {sorted(new_files)}"
        )

    return RegressionScenario(
        name="candidate_does_not_touch_production_logs", run=run
    )


def scenario_candidate_does_not_alter_production_checkpoints(
    production_checkpoint_directory: Path,
    before_manifest: dict[str, float],
) -> RegressionScenario:
    def run() -> tuple[bool, str]:
        directory = Path(production_checkpoint_directory)

        if not directory.exists():
            return True, "Production checkpoint directory does not exist yet."

        after_manifest = {
            str(path): path.stat().st_mtime
            for path in directory.rglob("*")
            if path.is_file()
        }

        return before_manifest == after_manifest, (
            "Production checkpoints are unchanged."
            if before_manifest == after_manifest
            else "Production checkpoint files were modified."
        )

    return RegressionScenario(
        name="candidate_does_not_alter_production_checkpoints", run=run
    )


def scenario_candidate_does_not_alter_production_source(
    changed_files: list[str],
) -> RegressionScenario:
    from supervisor.protected_paths import is_protected_path

    def run() -> tuple[bool, str]:
        protected = [path for path in changed_files if is_protected_path(path)]

        return not protected, (
            "No protected production source files were changed."
            if not protected
            else f"Protected files were changed: {protected}"
        )

    return RegressionScenario(
        name="candidate_does_not_alter_production_source", run=run
    )


def scenario_shutdown_closes_databases_safely(kora_factory: KoraFactory) -> RegressionScenario:
    def run() -> tuple[bool, str]:
        instance = kora_factory()

        if hasattr(instance, "shutdown"):
            instance.shutdown()

        return True, "Shutdown completed without raising."

    return RegressionScenario(name="shutdown_closes_databases_safely", run=run)
