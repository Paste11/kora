"""Durable, re-loadable evaluation records.

Purpose
-------
An evaluation is not trustworthy if it cannot be looked back at later:
what were the test results, what regression scenarios ran, what
benchmark comparisons were made, and what verdict did the evaluator
reach? This module persists exactly that, using the pattern already
established by ``rollback.manager.BackupRecord``: a SQLite index for
fast, durable lookup (id, candidate id, verdict, score, timestamp) plus
one JSON payload file per report holding the full detail (all
individual check/scenario/benchmark results), so reports can grow rich
without needing a wide, ever-changing SQL schema.

Responsibilities
-----------------
- Persist an ``EvaluationReport`` (SQLite index row + JSON payload
  file).
- Load a report back by id.
- List reports, optionally filtered by candidate id or verdict.

Inputs
------
An ``EvaluationReport`` dataclass instance to save, or a report id to
load.

Outputs
-------
``EvaluationReport`` instances (freshly constructed or reloaded from
disk).

Dependencies
------------
The standard library only (``sqlite3``, ``json``).

Failure Modes
--------------
- Requesting an unknown report id -> ``KeyError``.
- A payload file is missing/corrupt when loading -> ``RuntimeError``
  describing the report id (the SQLite index row alone is not enough to
  reconstruct a report).

Future Expansion
-----------------
- Historical trend queries across many evaluations of the same
  candidate lineage.
"""

from __future__ import annotations

import json
import sqlite3
from dataclasses import asdict, dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any
from uuid import uuid4

from config.settings import (
    EVALUATION_REPORT_DATABASE_FILE,
    EVALUATION_REPORT_DIRECTORY,
)


@dataclass
class EvaluationReport:
    """The full, persisted outcome of evaluating one candidate."""

    report_id: str
    candidate_id: str
    verdict: str
    score: float
    created_at: str
    test_results: dict[str, Any] = field(default_factory=dict)
    regression_results: list[dict[str, Any]] = field(default_factory=list)
    chat_benchmark_results: list[dict[str, Any]] = field(default_factory=list)
    benchmark_comparisons: list[dict[str, Any]] = field(default_factory=list)
    protected_paths_touched: list[str] = field(default_factory=list)
    reasons: list[str] = field(default_factory=list)

    def to_json(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_json(cls, data: dict[str, Any]) -> "EvaluationReport":
        return cls(**data)


class EvaluationReportStore:
    """Persists and retrieves ``EvaluationReport`` instances."""

    def __init__(
        self,
        database_path: Path = EVALUATION_REPORT_DATABASE_FILE,
        report_directory: Path = EVALUATION_REPORT_DIRECTORY,
    ) -> None:
        self.database_path = Path(database_path)
        self.database_path.parent.mkdir(parents=True, exist_ok=True)

        self.report_directory = Path(report_directory)
        self.report_directory.mkdir(parents=True, exist_ok=True)

        self.connection = sqlite3.connect(self.database_path)
        self.connection.row_factory = sqlite3.Row

        self._create_table()

    def _create_table(self) -> None:
        self.connection.execute(
            """
            CREATE TABLE IF NOT EXISTS evaluation_reports (
                report_id TEXT PRIMARY KEY,
                candidate_id TEXT NOT NULL,
                verdict TEXT NOT NULL,
                score REAL NOT NULL,
                created_at TEXT NOT NULL,
                payload_path TEXT NOT NULL
            )
            """
        )

        self.connection.execute(
            """
            CREATE INDEX IF NOT EXISTS idx_evaluation_reports_candidate
            ON evaluation_reports(candidate_id)
            """
        )

        self.connection.execute(
            """
            CREATE INDEX IF NOT EXISTS idx_evaluation_reports_verdict
            ON evaluation_reports(verdict)
            """
        )

        self.connection.commit()

    def save(self, report: EvaluationReport) -> EvaluationReport:
        """Persist ``report``'s SQLite index row and full JSON payload."""

        payload_path = self.report_directory / f"{report.report_id}.json"
        payload_path.write_text(
            json.dumps(report.to_json(), indent=2),
            encoding="utf-8",
        )

        self.connection.execute(
            """
            INSERT INTO evaluation_reports (
                report_id, candidate_id, verdict, score, created_at, payload_path
            )
            VALUES (?, ?, ?, ?, ?, ?)
            ON CONFLICT(report_id) DO UPDATE SET
                candidate_id = excluded.candidate_id,
                verdict = excluded.verdict,
                score = excluded.score,
                created_at = excluded.created_at,
                payload_path = excluded.payload_path
            """,
            (
                report.report_id,
                report.candidate_id,
                report.verdict,
                report.score,
                report.created_at,
                str(payload_path),
            ),
        )
        self.connection.commit()

        return report

    def load(self, report_id: str) -> EvaluationReport:
        row = self.connection.execute(
            "SELECT * FROM evaluation_reports WHERE report_id = ?",
            (report_id,),
        ).fetchone()

        if row is None:
            raise KeyError(f"Unknown evaluation report: {report_id}")

        payload_path = Path(row["payload_path"])

        if not payload_path.exists():
            raise RuntimeError(
                f"Evaluation report payload is missing for '{report_id}': "
                f"{payload_path}"
            )

        try:
            data = json.loads(payload_path.read_text(encoding="utf-8"))
        except json.JSONDecodeError as error:
            raise RuntimeError(
                f"Evaluation report payload for '{report_id}' is corrupt: {error}"
            ) from error

        return EvaluationReport.from_json(data)

    def list_reports(
        self,
        candidate_id: str | None = None,
        verdict: str | None = None,
    ) -> list[EvaluationReport]:
        query = "SELECT report_id FROM evaluation_reports WHERE 1 = 1"
        parameters: list[Any] = []

        if candidate_id is not None:
            query += " AND candidate_id = ?"
            parameters.append(candidate_id)

        if verdict is not None:
            query += " AND verdict = ?"
            parameters.append(verdict)

        query += " ORDER BY created_at DESC"

        rows = self.connection.execute(query, parameters).fetchall()

        return [self.load(row["report_id"]) for row in rows]

    def close(self) -> None:
        self.connection.close()


def new_report_id() -> str:
    """Generate a fresh, sortable, collision-resistant report id."""

    return f"{datetime.now().strftime('%Y%m%d_%H%M%S_%f')}_{uuid4().hex[:8]}"
