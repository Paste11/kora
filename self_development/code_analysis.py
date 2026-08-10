"""Lightweight static analysis of a proposal's affected files.

Purpose
-------
Before spending time building a workspace, running a candidate's tests,
and evaluating it, it is worth a cheap, fast check that the files a
proposal names actually make sense: do they exist (or are they
deliberately new), is their Python syntax valid, and do any of them
fall under a protected path (informational only — the *evaluator* and
*promotion policy* are what actually enforce protected-path handling;
this module only surfaces the fact early so proposal authors are not
surprised later).

Responsibilities
-----------------
- Report, per affected file, whether it currently exists, whether its
  Python syntax parses (for ``.py`` files), and whether it falls under
  a protected path.
- Aggregate those into one ``CodeAnalysisReport`` with a
  ``safe_to_proceed`` verdict based purely on syntax validity (a
  proposal naming a protected path is still safe to *analyze and
  build*; it will simply be forced to manual review much later, during
  promotion).

Inputs
------
A ``self_development.proposal.Proposal`` and the directory (workspace
or production) its affected file paths should be resolved against.

Outputs
-------
A ``CodeAnalysisReport``: one ``FileAnalysis`` per affected file plus
an overall verdict.

Dependencies
------------
``supervisor.protected_paths.is_protected_path``, the standard
library's ``ast`` module for syntax checking.

Failure Modes
--------------
None; a file that cannot be read or parsed is reported as a syntax
failure in its own ``FileAnalysis`` entry rather than raising, so one
bad file never aborts analysis of the rest.

Future Expansion
-----------------
- Cyclomatic complexity / line-count heuristics.
- Detecting obviously duplicated code across affected files.
"""

from __future__ import annotations

import ast
from dataclasses import dataclass, field
from pathlib import Path

from self_development.proposal import Proposal
from supervisor.protected_paths import is_protected_path


@dataclass
class FileAnalysis:
    """The analysis result for one affected file."""

    relative_path: str
    exists: bool
    is_new_file: bool
    is_protected: bool
    syntax_valid: bool
    syntax_error: str | None
    line_count: int


@dataclass
class CodeAnalysisReport:
    """The aggregate analysis of every file a proposal names."""

    proposal_id: str
    files: list[FileAnalysis] = field(default_factory=list)

    @property
    def safe_to_proceed(self) -> bool:
        """True unless any named file has invalid Python syntax.

        Protected-path involvement does not block analysis; it is
        surfaced via ``protected_files`` for callers to act on (e.g. by
        requiring extra caution), and is authoritatively enforced later
        by ``evaluation.evaluator`` and ``promotion.promotion_policy``.
        """

        return all(file.syntax_valid for file in self.files)

    @property
    def protected_files(self) -> list[str]:
        return [file.relative_path for file in self.files if file.is_protected]

    @property
    def new_files(self) -> list[str]:
        return [file.relative_path for file in self.files if file.is_new_file]


class CodeAnalyzer:
    """Performs fast, deterministic static analysis on a proposal's files."""

    def analyze(self, proposal: Proposal, base_directory: Path) -> CodeAnalysisReport:
        """Analyze every file ``proposal.affected_files`` names, relative to ``base_directory``."""

        base_directory = Path(base_directory)
        files: list[FileAnalysis] = []

        for relative_path in proposal.affected_files:
            files.append(
                self._analyze_one(relative_path, base_directory)
            )

        return CodeAnalysisReport(proposal_id=proposal.proposal_id, files=files)

    @staticmethod
    def _analyze_one(relative_path: str, base_directory: Path) -> FileAnalysis:
        full_path = base_directory / relative_path
        exists = full_path.is_file()
        is_protected = is_protected_path(relative_path)

        if not exists:
            return FileAnalysis(
                relative_path=relative_path,
                exists=False,
                is_new_file=True,
                is_protected=is_protected,
                syntax_valid=True,
                syntax_error=None,
                line_count=0,
            )

        try:
            content = full_path.read_text(encoding="utf-8")
        except (UnicodeDecodeError, OSError) as error:
            return FileAnalysis(
                relative_path=relative_path,
                exists=True,
                is_new_file=False,
                is_protected=is_protected,
                syntax_valid=False,
                syntax_error=f"Could not read file: {error}",
                line_count=0,
            )

        if not content:
            line_count = 0
        elif content.endswith("\n"):
            line_count = content.count("\n")
        else:
            line_count = content.count("\n") + 1

        if not relative_path.endswith(".py"):
            return FileAnalysis(
                relative_path=relative_path,
                exists=True,
                is_new_file=False,
                is_protected=is_protected,
                syntax_valid=True,
                syntax_error=None,
                line_count=line_count,
            )

        try:
            ast.parse(content, filename=relative_path)
        except SyntaxError as error:
            return FileAnalysis(
                relative_path=relative_path,
                exists=True,
                is_new_file=False,
                is_protected=is_protected,
                syntax_valid=False,
                syntax_error=str(error),
                line_count=line_count,
            )

        return FileAnalysis(
            relative_path=relative_path,
            exists=True,
            is_new_file=False,
            is_protected=is_protected,
            syntax_valid=True,
            syntax_error=None,
            line_count=line_count,
        )
