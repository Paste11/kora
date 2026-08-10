"""Shared pytest fixtures for Project Kora's automated test suite.

All fixtures in this module isolate tests from real project state
(logs, memory database, knowledge database, correction datasets) by
redirecting file I/O into pytest's per-test ``tmp_path`` directory.
This guarantees tests are repeatable, parallel-safe, and never mutate
Ella's real data.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from core.audit_log import AuditLog
from knowledge.graph import KnowledgeGraph
from learning.engine import LearningEngine
from memory.database import MemoryDatabase


@pytest.fixture
def audit_log(tmp_path: Path) -> AuditLog:
    """An AuditLog writing to an isolated temporary directory."""
    return AuditLog(log_directory=tmp_path / "logs")


@pytest.fixture
def memory_database(tmp_path: Path) -> MemoryDatabase:
    """A MemoryDatabase backed by a temporary SQLite file."""
    database = MemoryDatabase(database_path=tmp_path / "memory.db")
    yield database
    database.close()


@pytest.fixture
def knowledge_graph(tmp_path: Path) -> KnowledgeGraph:
    """A KnowledgeGraph backed by a temporary SQLite file."""
    graph = KnowledgeGraph(database_path=tmp_path / "knowledge.db")
    yield graph
    graph.close()


@pytest.fixture
def learning_engine(tmp_path: Path, audit_log: AuditLog) -> LearningEngine:
    """A LearningEngine writing corrections to a temporary directory."""
    return LearningEngine(
        audit_log=audit_log,
        dataset_directory=tmp_path / "corrections",
    )
