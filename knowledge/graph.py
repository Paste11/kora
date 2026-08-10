from __future__ import annotations

import json
import sqlite3
from datetime import datetime
from pathlib import Path
from typing import Any


PROJECT_ROOT = Path(__file__).resolve().parents[1]
GRAPH_FILE = PROJECT_ROOT / "knowledge" / "kora_knowledge.db"


class KnowledgeGraph:
    def __init__(self, database_path: Path = GRAPH_FILE) -> None:
        self.database_path = Path(database_path)
        self.database_path.parent.mkdir(parents=True, exist_ok=True)

        self.connection = sqlite3.connect(self.database_path)
        self.connection.row_factory = sqlite3.Row

        self._create_tables()

    def _create_tables(self) -> None:
        self.connection.execute(
            """
            CREATE TABLE IF NOT EXISTS entities (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                name TEXT NOT NULL,
                entity_type TEXT NOT NULL,
                description TEXT NOT NULL DEFAULT '',
                metadata TEXT NOT NULL DEFAULT '{}',
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL,
                active INTEGER NOT NULL DEFAULT 1,
                UNIQUE(name, entity_type)
            )
            """
        )

        self.connection.execute(
            """
            CREATE TABLE IF NOT EXISTS relationships (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                source_entity_id INTEGER NOT NULL,
                relationship_type TEXT NOT NULL,
                target_entity_id INTEGER NOT NULL,
                confidence REAL NOT NULL DEFAULT 1.0,
                metadata TEXT NOT NULL DEFAULT '{}',
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL,
                active INTEGER NOT NULL DEFAULT 1,
                FOREIGN KEY(source_entity_id)
                    REFERENCES entities(id),
                FOREIGN KEY(target_entity_id)
                    REFERENCES entities(id),
                UNIQUE(
                    source_entity_id,
                    relationship_type,
                    target_entity_id
                )
            )
            """
        )

        self.connection.execute(
            """
            CREATE INDEX IF NOT EXISTS idx_entities_name
            ON entities(name)
            """
        )

        self.connection.execute(
            """
            CREATE INDEX IF NOT EXISTS idx_relationships_source
            ON relationships(source_entity_id)
            """
        )

        self.connection.execute(
            """
            CREATE INDEX IF NOT EXISTS idx_relationships_target
            ON relationships(target_entity_id)
            """
        )

        self.connection.commit()

    def add_entity(
        self,
        name: str,
        entity_type: str,
        description: str = "",
        metadata: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        name = name.strip()
        entity_type = entity_type.strip().lower()

        if not name:
            raise ValueError("Entity name cannot be empty.")

        if not entity_type:
            raise ValueError("Entity type cannot be empty.")

        existing = self.find_entity(
            name=name,
            entity_type=entity_type,
        )

        if existing is not None:
            return existing

        now = datetime.now().isoformat(timespec="microseconds")

        cursor = self.connection.execute(
            """
            INSERT INTO entities (
                name,
                entity_type,
                description,
                metadata,
                created_at,
                updated_at,
                active
            )
            VALUES (?, ?, ?, ?, ?, ?, 1)
            """,
            (
                name,
                entity_type,
                description,
                json.dumps(metadata or {}),
                now,
                now,
            ),
        )

        self.connection.commit()

        entity = self.get_entity(int(cursor.lastrowid))

        if entity is None:
            raise RuntimeError("Entity was created but could not be loaded.")

        return entity

    def find_entity(
        self,
        name: str,
        entity_type: str | None = None,
    ) -> dict[str, Any] | None:
        if entity_type is None:
            row = self.connection.execute(
                """
                SELECT *
                FROM entities
                WHERE LOWER(name) = LOWER(?)
                  AND active = 1
                ORDER BY updated_at DESC
                LIMIT 1
                """,
                (name,),
            ).fetchone()
        else:
            row = self.connection.execute(
                """
                SELECT *
                FROM entities
                WHERE LOWER(name) = LOWER(?)
                  AND entity_type = ?
                  AND active = 1
                LIMIT 1
                """,
                (
                    name,
                    entity_type.lower(),
                ),
            ).fetchone()

        return self._entity_to_dict(row) if row else None

    def get_entity(
        self,
        entity_id: int,
    ) -> dict[str, Any] | None:
        row = self.connection.execute(
            """
            SELECT *
            FROM entities
            WHERE id = ?
              AND active = 1
            """,
            (entity_id,),
        ).fetchone()

        return self._entity_to_dict(row) if row else None

    def search_entities(
        self,
        query: str,
        entity_type: str | None = None,
        limit: int = 20,
    ) -> list[dict[str, Any]]:
        sql = """
            SELECT *
            FROM entities
            WHERE active = 1
              AND (
                    name LIKE ?
                    OR description LIKE ?
                  )
        """

        parameters: list[Any] = [
            f"%{query}%",
            f"%{query}%",
        ]

        if entity_type is not None:
            sql += " AND entity_type = ?"
            parameters.append(entity_type.lower())

        sql += """
            ORDER BY updated_at DESC
            LIMIT ?
        """

        parameters.append(limit)

        rows = self.connection.execute(
            sql,
            parameters,
        ).fetchall()

        return [
            self._entity_to_dict(row)
            for row in rows
        ]

    def _entity_for_link(
        self,
        name: str,
        entity_type: str | None,
    ) -> dict[str, Any]:
        """Find the entity a relationship means, creating one only if new.

        Entities are unique on ``(name, entity_type)``, which is right -
        "Kora the assistant" and "Kora the project" are genuinely two
        things. But relationships are written by name alone, and the old
        default of ``entity_type="concept"`` turned every such link into
        a *new* concept-typed entity. Connecting a fact to "Kora" created
        an empty second Kora and pointed the relationship at that, while
        the Kora holding the description sat orphaned beside it.

        So an explicit ``entity_type`` is still honoured exactly as
        before - that is the caller stating which one they mean. Passing
        nothing now means "whichever entity already has this name", and
        only falls back to creating a concept when the name is genuinely
        unknown.
        """

        if entity_type is not None:
            return self.add_entity(name=name, entity_type=entity_type)

        existing = self.find_entity(name=name)

        if existing is not None:
            return existing

        return self.add_entity(name=name, entity_type="concept")

    def add_relationship(
        self,
        source_name: str,
        relationship_type: str,
        target_name: str,
        source_type: str | None = None,
        target_type: str | None = None,
        confidence: float = 1.0,
        metadata: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        if not 0.0 <= confidence <= 1.0:
            raise ValueError(
                "Confidence must be between 0.0 and 1.0."
            )

        relationship_type = (
            relationship_type
            .strip()
            .lower()
            .replace(" ", "_")
        )

        if not relationship_type:
            raise ValueError(
                "Relationship type cannot be empty."
            )

        source = self._entity_for_link(source_name, source_type)
        target = self._entity_for_link(target_name, target_type)

        existing = self.connection.execute(
            """
            SELECT *
            FROM relationships
            WHERE source_entity_id = ?
              AND relationship_type = ?
              AND target_entity_id = ?
              AND active = 1
            """,
            (
                source["id"],
                relationship_type,
                target["id"],
            ),
        ).fetchone()

        if existing is not None:
            return self._relationship_to_dict(existing)

        now = datetime.now().isoformat(timespec="microseconds")

        cursor = self.connection.execute(
            """
            INSERT INTO relationships (
                source_entity_id,
                relationship_type,
                target_entity_id,
                confidence,
                metadata,
                created_at,
                updated_at,
                active
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, 1)
            """,
            (
                source["id"],
                relationship_type,
                target["id"],
                confidence,
                json.dumps(metadata or {}),
                now,
                now,
            ),
        )

        self.connection.commit()

        relationship = self.get_relationship(
            int(cursor.lastrowid)
        )

        if relationship is None:
            raise RuntimeError(
                "Relationship was created but could not be loaded."
            )

        return relationship

    def get_relationship(
        self,
        relationship_id: int,
    ) -> dict[str, Any] | None:
        row = self.connection.execute(
            """
            SELECT
                r.*,
                source.name AS source_name,
                source.entity_type AS source_type,
                target.name AS target_name,
                target.entity_type AS target_type
            FROM relationships r
            JOIN entities source
                ON source.id = r.source_entity_id
            JOIN entities target
                ON target.id = r.target_entity_id
            WHERE r.id = ?
              AND r.active = 1
            """,
            (relationship_id,),
        ).fetchone()

        return (
            self._relationship_to_dict(row)
            if row
            else None
        )

    def related_to(
        self,
        entity_name: str,
        relationship_type: str | None = None,
        direction: str = "outgoing",
        limit: int = 50,
    ) -> list[dict[str, Any]]:
        entity = self.find_entity(entity_name)

        if entity is None:
            return []

        if direction not in {
            "outgoing",
            "incoming",
            "both",
        }:
            raise ValueError(
                "Direction must be outgoing, incoming, or both."
            )

        results: list[dict[str, Any]] = []

        if direction in {"outgoing", "both"}:
            sql = """
                SELECT
                    r.*,
                    source.name AS source_name,
                    source.entity_type AS source_type,
                    target.name AS target_name,
                    target.entity_type AS target_type
                FROM relationships r
                JOIN entities source
                    ON source.id = r.source_entity_id
                JOIN entities target
                    ON target.id = r.target_entity_id
                WHERE r.source_entity_id = ?
                  AND r.active = 1
            """

            parameters: list[Any] = [entity["id"]]

            if relationship_type is not None:
                sql += " AND r.relationship_type = ?"
                parameters.append(
                    relationship_type.lower().replace(" ", "_")
                )

            sql += " LIMIT ?"
            parameters.append(limit)

            rows = self.connection.execute(
                sql,
                parameters,
            ).fetchall()

            results.extend(
                self._relationship_to_dict(row)
                for row in rows
            )

        if direction in {"incoming", "both"}:
            sql = """
                SELECT
                    r.*,
                    source.name AS source_name,
                    source.entity_type AS source_type,
                    target.name AS target_name,
                    target.entity_type AS target_type
                FROM relationships r
                JOIN entities source
                    ON source.id = r.source_entity_id
                JOIN entities target
                    ON target.id = r.target_entity_id
                WHERE r.target_entity_id = ?
                  AND r.active = 1
            """

            parameters = [entity["id"]]

            if relationship_type is not None:
                sql += " AND r.relationship_type = ?"
                parameters.append(
                    relationship_type.lower().replace(" ", "_")
                )

            sql += " LIMIT ?"
            parameters.append(limit)

            rows = self.connection.execute(
                sql,
                parameters,
            ).fetchall()

            results.extend(
                self._relationship_to_dict(row)
                for row in rows
            )

        return results[:limit]

    def list_entities(
        self,
        limit: int = 100,
    ) -> list[dict[str, Any]]:
        rows = self.connection.execute(
            """
            SELECT *
            FROM entities
            WHERE active = 1
            ORDER BY updated_at DESC, id DESC
            LIMIT ?
            """,
            (limit,),
        ).fetchall()

        return [
            self._entity_to_dict(row)
            for row in rows
        ]

    def list_relationships(
        self,
        limit: int = 100,
    ) -> list[dict[str, Any]]:
        rows = self.connection.execute(
            """
            SELECT
                r.*,
                source.name AS source_name,
                source.entity_type AS source_type,
                target.name AS target_name,
                target.entity_type AS target_type
            FROM relationships r
            JOIN entities source
                ON source.id = r.source_entity_id
            JOIN entities target
                ON target.id = r.target_entity_id
            WHERE r.active = 1
            ORDER BY r.updated_at DESC, r.id DESC
            LIMIT ?
            """,
            (limit,),
        ).fetchall()

        return [
            self._relationship_to_dict(row)
            for row in rows
        ]

    def count_entities(self) -> int:
        row = self.connection.execute(
            """
            SELECT COUNT(*) AS count
            FROM entities
            WHERE active = 1
            """
        ).fetchone()

        return int(row["count"])

    def count_relationships(self) -> int:
        row = self.connection.execute(
            """
            SELECT COUNT(*) AS count
            FROM relationships
            WHERE active = 1
            """
        ).fetchone()

        return int(row["count"])

    def remove_relationship(
        self,
        relationship_id: int,
    ) -> None:
        now = datetime.now().isoformat(timespec="microseconds")

        cursor = self.connection.execute(
            """
            UPDATE relationships
            SET active = 0,
                updated_at = ?
            WHERE id = ?
            """,
            (
                now,
                relationship_id,
            ),
        )

        self.connection.commit()

        if cursor.rowcount == 0:
            raise KeyError(
                f"Relationship not found: {relationship_id}"
            )

    def close(self) -> None:
        self.connection.close()

    @staticmethod
    def _entity_to_dict(
        row: sqlite3.Row,
    ) -> dict[str, Any]:
        result = dict(row)
        result["metadata"] = json.loads(
            result["metadata"]
        )
        result["active"] = bool(
            result["active"]
        )
        return result

    @staticmethod
    def _relationship_to_dict(
        row: sqlite3.Row,
    ) -> dict[str, Any]:
        result = dict(row)
        result["metadata"] = json.loads(
            result["metadata"]
        )
        result["active"] = bool(
            result["active"]
        )
        return result