"""Unit tests for supervisor.health_check."""

from __future__ import annotations

import sqlite3
from pathlib import Path

import pytest

from config.supervisor_config import HealthCheckConfig
from supervisor.health_check import (
    CheckOutcome,
    CheckSeverity,
    CheckStatus,
    HealthCheck,
    HealthCheckRunner,
    check_audit_log_directory_writable,
    check_disk_space,
    check_external_drive_present,
    check_project_root_exists,
    check_python_environment_usable,
    check_required_packages_import,
)


@pytest.fixture
def runner() -> HealthCheckRunner:
    return HealthCheckRunner()


def test_passing_check_produces_passed_status(runner: HealthCheckRunner) -> None:
    check = HealthCheck(
        name="always_passes",
        severity=CheckSeverity.REQUIRED,
        run=lambda: CheckOutcome(passed=True, message="ok"),
    )

    report = runner.run([check])

    assert report.results[0].status == CheckStatus.PASSED
    assert report.overall_passed is True


def test_failing_required_check_fails_the_report(runner: HealthCheckRunner) -> None:
    check = HealthCheck(
        name="always_fails",
        severity=CheckSeverity.REQUIRED,
        run=lambda: CheckOutcome(passed=False, message="nope"),
    )

    report = runner.run([check])

    assert report.overall_passed is False
    assert len(report.failed_required_checks) == 1


def test_failing_advisory_check_does_not_fail_the_report(runner: HealthCheckRunner) -> None:
    check = HealthCheck(
        name="advisory_fails",
        severity=CheckSeverity.ADVISORY,
        run=lambda: CheckOutcome(passed=False, message="meh"),
    )

    report = runner.run([check])

    assert report.overall_passed is True
    assert len(report.failed_advisory_checks) == 1


def test_check_raising_exception_becomes_error_status(runner: HealthCheckRunner) -> None:
    def broken() -> CheckOutcome:
        raise ValueError("kaboom")

    check = HealthCheck(name="broken", severity=CheckSeverity.REQUIRED, run=broken)

    report = runner.run([check])

    assert report.results[0].status == CheckStatus.ERROR
    assert report.results[0].exception is not None
    assert report.overall_passed is False


def test_project_root_exists_check_passes_for_real_directory(tmp_path: Path) -> None:
    check = check_project_root_exists(tmp_path)
    outcome = check.run()

    assert outcome.passed is True


def test_project_root_exists_check_fails_for_missing_directory(tmp_path: Path) -> None:
    check = check_project_root_exists(tmp_path / "missing")
    outcome = check.run()

    assert outcome.passed is False


def test_audit_log_directory_writable_check(tmp_path: Path) -> None:
    check = check_audit_log_directory_writable(tmp_path / "logs")
    outcome = check.run()

    assert outcome.passed is True


def test_disk_space_check_passes_with_low_minimum(tmp_path: Path) -> None:
    config = HealthCheckConfig(minimum_free_disk_space_gb=0.0)
    check = check_disk_space(tmp_path, config=config)
    outcome = check.run()

    assert outcome.passed is True


def test_disk_space_check_fails_with_impossible_minimum(tmp_path: Path) -> None:
    config = HealthCheckConfig(minimum_free_disk_space_gb=1_000_000.0)
    check = check_disk_space(tmp_path, config=config)
    outcome = check.run()

    assert outcome.passed is False


def test_external_drive_check_skips_when_not_configured() -> None:
    check = check_external_drive_present(None)
    outcome = check.run()

    assert outcome.passed is True
    assert outcome.metadata["configured"] is False


def test_external_drive_check_fails_when_missing(tmp_path: Path) -> None:
    check = check_external_drive_present(tmp_path / "no_such_drive")
    outcome = check.run()

    assert outcome.passed is False


def test_python_environment_usable_check_always_passes() -> None:
    check = check_python_environment_usable()
    outcome = check.run()

    assert outcome.passed is True


def test_required_packages_import_check_detects_missing_package() -> None:
    check = check_required_packages_import(["os", "this_package_does_not_exist_kora"])
    outcome = check.run()

    assert outcome.passed is False
    assert "this_package_does_not_exist_kora" in outcome.metadata["missing"]


def test_required_packages_import_check_passes_for_stdlib() -> None:
    check = check_required_packages_import(["os", "sys", "json"])
    outcome = check.run()

    assert outcome.passed is True
