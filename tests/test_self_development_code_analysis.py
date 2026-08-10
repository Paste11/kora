"""Unit tests for self_development.code_analysis."""

from __future__ import annotations

from pathlib import Path

import pytest

from self_development.code_analysis import CodeAnalyzer
from self_development.proposal import Proposal, ProposalRisk


def _make_proposal(affected_files: list[str]) -> Proposal:
    return Proposal.new(
        description="Test proposal",
        reason="Testing code analysis",
        affected_files=affected_files,
        risk=ProposalRisk.LOW,
        estimated_benefit="none",
        author="tester",
    )


@pytest.fixture
def analyzer() -> CodeAnalyzer:
    return CodeAnalyzer()


def test_existing_valid_python_file_is_safe(analyzer: CodeAnalyzer, tmp_path: Path) -> None:
    (tmp_path / "sample.py").write_text("def add(a, b):\n    return a + b\n", encoding="utf-8")
    proposal = _make_proposal(["sample.py"])

    report = analyzer.analyze(proposal, base_directory=tmp_path)

    assert report.safe_to_proceed is True
    assert report.files[0].exists is True
    assert report.files[0].syntax_valid is True


def test_invalid_python_syntax_is_flagged(analyzer: CodeAnalyzer, tmp_path: Path) -> None:
    (tmp_path / "broken.py").write_text("def broken(:\n    pass\n", encoding="utf-8")
    proposal = _make_proposal(["broken.py"])

    report = analyzer.analyze(proposal, base_directory=tmp_path)

    assert report.safe_to_proceed is False
    assert report.files[0].syntax_valid is False
    assert report.files[0].syntax_error is not None


def test_missing_file_is_treated_as_new_file(analyzer: CodeAnalyzer, tmp_path: Path) -> None:
    proposal = _make_proposal(["does_not_exist_yet.py"])

    report = analyzer.analyze(proposal, base_directory=tmp_path)

    assert report.files[0].exists is False
    assert report.files[0].is_new_file is True
    assert report.safe_to_proceed is True
    assert "does_not_exist_yet.py" in report.new_files


def test_protected_path_is_flagged_but_does_not_block(
    analyzer: CodeAnalyzer, tmp_path: Path
) -> None:
    (tmp_path / "supervisor").mkdir()
    (tmp_path / "supervisor" / "supervisor.py").write_text("x = 1\n", encoding="utf-8")
    proposal = _make_proposal(["supervisor/supervisor.py"])

    report = analyzer.analyze(proposal, base_directory=tmp_path)

    assert "supervisor/supervisor.py" in report.protected_files
    assert report.safe_to_proceed is True


def test_non_python_file_is_not_syntax_checked(analyzer: CodeAnalyzer, tmp_path: Path) -> None:
    (tmp_path / "notes.md").write_text("# Not python at all (((", encoding="utf-8")
    proposal = _make_proposal(["notes.md"])

    report = analyzer.analyze(proposal, base_directory=tmp_path)

    assert report.files[0].syntax_valid is True
    assert report.safe_to_proceed is True


def test_multiple_files_are_each_analyzed_independently(
    analyzer: CodeAnalyzer, tmp_path: Path
) -> None:
    (tmp_path / "good.py").write_text("x = 1\n", encoding="utf-8")
    (tmp_path / "bad.py").write_text("def (:\n", encoding="utf-8")
    proposal = _make_proposal(["good.py", "bad.py"])

    report = analyzer.analyze(proposal, base_directory=tmp_path)

    assert report.safe_to_proceed is False
    assert len(report.files) == 2
    good_result = next(f for f in report.files if f.relative_path == "good.py")
    bad_result = next(f for f in report.files if f.relative_path == "bad.py")
    assert good_result.syntax_valid is True
    assert bad_result.syntax_valid is False


def test_line_count_is_reported(analyzer: CodeAnalyzer, tmp_path: Path) -> None:
    (tmp_path / "sample.py").write_text("a = 1\nb = 2\nc = 3\n", encoding="utf-8")
    proposal = _make_proposal(["sample.py"])

    report = analyzer.analyze(proposal, base_directory=tmp_path)

    assert report.files[0].line_count == 3
