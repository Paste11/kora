from __future__ import annotations

import json
import sqlite3
from datetime import datetime
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[1]
MEMORY_FILE = PROJECT_ROOT / "memory" / "kora_memory.db"


class MemoryDatabase:
    def __init__(self, database_path: Path = MEMORY_FILE) -> None:
        self.database_path = Path(database_path)
        self.database_path.parent.mkdir(parents=True, exist_ok=True)

        self.connection = sqlite3.connect(self.database_path)
        self.connection.row_factory = sqlite3.Row

        self._create_tables()

    def _create_tables(self) -> None:
        self.connection.execute(
            """
            CREATE TABLE IF NOT EXISTS memories (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                memory_type TEXT NOT NULL,
                subject TEXT NOT NULL,
                content TEXT NOT NULL,
                scope TEXT NOT NULL DEFAULT 'global',
                importance INTEGER NOT NULL DEFAULT 5,
                confidence REAL NOT NULL DEFAULT 1.0,
                metadata TEXT NOT NULL DEFAULT '{}',
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL,
                active INTEGER NOT NULL DEFAULT 1
            )
            """
        )

        self.connection.execute(
            """
            CREATE INDEX IF NOT EXISTS idx_memories_subject
            ON memories(subject)
            """
        )

        self.connection.execute(
            """
            CREATE INDEX IF NOT EXISTS idx_memories_type
            ON memories(memory_type)
            """
        )

        self.connection.commit()

    def add_memory(
        self,
        memory_type: str,
        subject: str,
        content: str,
        scope: str = "global",
        importance: int = 5,
        confidence: float = 1.0,
        metadata: dict[str, Any] | None = None,
    ) -> int:
        if not 1 <= importance <= 10:
            raise ValueError("Importance must be between 1 and 10.")

        now = datetime.now().isoformat(timespec="microseconds")

        cursor = self.connection.execute(
            """
            INSERT INTO memories (
                memory_type,
                subject,
                content,
                scope,
                importance,
                confidence,
                metadata,
                created_at,
                updated_at,
                active
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, 1)
            """,
            (
                memory_type,
                subject,
                content,
                scope,
                importance,
                confidence,
                json.dumps(metadata or {}),
                now,
                now,
            ),
        )

        self.connection.commit()
        return int(cursor.lastrowid)

    def get_memory(self, memory_id: int) -> dict[str, Any] | None:
        row = self.connection.execute(
            """
            SELECT *
            FROM memories
            WHERE id = ? AND active = 1
            """,
            (memory_id,),
        ).fetchone()

        return self._row_to_dict(row) if row else None

    def search(
        self,
        query: str,
        memory_type: str | None = None,
        scope: str | None = None,
        limit: int = 20,
    ) -> list[dict[str, Any]]:
        sql = """
            SELECT *
            FROM memories
            WHERE active = 1
              AND (
                    subject LIKE ?
                    OR content LIKE ?
                  )
        """

        parameters: list[Any] = [
            f"%{query}%",
            f"%{query}%",
        ]

        if memory_type is not None:
            sql += " AND memory_type = ?"
            parameters.append(memory_type)

        if scope is not None:
            sql += " AND scope = ?"
            parameters.append(scope)

        sql += """
            ORDER BY importance DESC, updated_at DESC, id DESC
            LIMIT ?
        """

        parameters.append(limit)

        rows = self.connection.execute(
            sql,
            parameters,
        ).fetchall()

        return [self._row_to_dict(row) for row in rows]

    def list_recent(self, limit: int = 20) -> list[dict[str, Any]]:
        rows = self.connection.execute(
            """
            SELECT *
            FROM memories
            WHERE active = 1
            ORDER BY updated_at DESC, id DESC
            LIMIT ?
            """,
            (limit,),
        ).fetchall()

        return [self._row_to_dict(row) for row in rows]

    def count_active(self) -> int:
        row = self.connection.execute(
            """
            SELECT COUNT(*) AS count
            FROM memories
            WHERE active = 1
            """,
        ).fetchone()

        return int(row["count"])

    def update_memory(
        self,
        memory_id: int,
        content: str,
        importance: int | None = None,
        confidence: float | None = None,
    ) -> None:
        existing = self.get_memory(memory_id)

        if existing is None:
            raise KeyError(f"Memory not found: {memory_id}")

        new_importance = (
            importance
            if importance is not None
            else existing["importance"]
        )

        new_confidence = (
            confidence
            if confidence is not None
            else existing["confidence"]
        )

        now = datetime.now().isoformat(timespec="microseconds")

        self.connection.execute(
            """
            UPDATE memories
            SET content = ?,
                importance = ?,
                confidence = ?,
                updated_at = ?
            WHERE id = ?
            """,
            (
                content,
                new_importance,
                new_confidence,
                now,
                memory_id,
            ),
        )

        self.connection.commit()

    def forget_memory(self, memory_id: int) -> None:
        now = datetime.now().isoformat(timespec="microseconds")

        cursor = self.connection.execute(
            """
            UPDATE memories
            SET active = 0,
                updated_at = ?
            WHERE id = ?
            """,
            (
                now,
                memory_id,
            ),
        )

        self.connection.commit()

        if cursor.rowcount == 0:
            raise KeyError(f"Memory not found: {memory_id}")

    def close(self) -> None:
        self.connection.close()

    @staticmethod
    def _row_to_dict(row: sqlite3.Row) -> dict[str, Any]:
        result = dict(row)
        result["metadata"] = json.loads(result["metadata"])
        result["active"] = bool(result["active"])
        return result