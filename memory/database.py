from __future__ import annotations

import difflib
import json
import re
import sqlite3
from datetime import datetime
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[1]
MEMORY_FILE = PROJECT_ROOT / "memory" / "kora_memory.db"


_SEARCH_WORD = re.compile(r"[^\W_]+")
MAX_SEARCH_WORDS = 8

# How alike two contents under the same subject must be to count
# as the same fact. High on purpose: "likes tea" and "likes
# coffee" are one word apart and are not the same memory.
DUPLICATE_SIMILARITY = 0.9


def _normalise(text: str) -> str:
    """Lower-case, collapse whitespace, drop edge punctuation."""

    return " ".join(text.lower().split()).strip(' .,;:!?"\'')


#: Words too common to mean anything. Without this, every query matches
#: every memory: "what is the weather" would find a note because it says
#: "the", and retrieval would fill the prompt with unrelated facts.
STOP_WORDS = frozenset(
    "a an and are as at be been but by did do does for from had has have "
    "how i if in into is it its me my of on or our she so than that the "
    "their them then there they this to was we were what when where which "
    "who why will with you your".split()
)


def search_words(query: str) -> list[str]:
    """Split a query into the distinct words worth searching for.

    Letters and digits only, which also means no LIKE wildcard can be
    smuggled in through the query text, and common words are dropped so a
    question is searched for its nouns rather than its grammar. A query
    with nothing but stop words yields no words.
    """

    words: list[str] = []

    for word in _SEARCH_WORD.findall(query.lower()):
        if word in STOP_WORDS or word in words:
            continue

        words.append(word)

        if len(words) == MAX_SEARCH_WORDS:
            break

    return words


class MemoryDatabase:
    def __init__(self, database_path: Path = MEMORY_FILE) -> None:
        self.database_path = Path(database_path)
        self.database_path.parent.mkdir(parents=True, exist_ok=True)

        # The API server builds this on the event loop but capability
        # handlers run on worker threads, so a thread-bound connection
        # turns an ordinary request into a ProgrammingError. SQLite
        # connections are safe across threads when access is serialised,
        # which it is here: one connection per process, no pool.
        self.connection = sqlite3.connect(self.database_path, check_same_thread=False)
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

    def find_duplicate(
        self,
        subject: str,
        content: str,
        threshold: float = DUPLICATE_SIMILARITY,
    ) -> dict[str, Any] | None:
        """An existing memory that already says this, if any.

        Same subject (ignoring case and surrounding space) plus
        content that is identical after normalisation or nearly
        identical by character similarity. Deliberately narrow:
        facts about one subject routinely differ by a single word,
        and those are different facts, so the bar is high.
        """

        rows = self.connection.execute(
            """
            SELECT *
            FROM memories
            WHERE active = 1
              AND lower(trim(subject)) = lower(trim(?))
            """,
            (subject,),
        ).fetchall()

        wanted = _normalise(content)

        if not wanted:
            return None

        for row in rows:
            existing = _normalise(row["content"])

            if existing == wanted:
                return self._row_to_dict(row)

            similarity = difflib.SequenceMatcher(
                None, existing, wanted
            ).ratio()

            if similarity >= threshold:
                return self._row_to_dict(row)

        return None

    def search(
        self,
        query: str,
        memory_type: str | None = None,
        scope: str | None = None,
        limit: int = 20,
    ) -> list[dict[str, Any]]:
        """Find memories by words rather than by the whole phrase.

        The query is split into distinct words and any one of them is
        enough to match, so "drive cable" finds a memory that mentions the
        drive as well as one that mentions a cable - searching for the
        literal phrase found neither unless a memory happened to contain
        both words adjacently.

        Memories are ranked by how many distinct query words they contain,
        so a memory covering both words still comes first; importance and
        recency break ties, as before.

        Each word is compared against subject and content separately,
        which is what "either field may match" always meant.
        """

        words = search_words(query)

        conditions = ["active = 1"]
        parameters: list[Any] = []
        score_sql = "0"
        score_parameters: list[Any] = []

        if words:
            word_conditions: list[str] = []
            score_parts: list[str] = []


            for word in words:
                pattern = f"%{word}%"

                word_conditions.append("(subject LIKE ? OR content LIKE ?)")
                score_parts.append(
                    "(CASE WHEN subject LIKE ? OR content LIKE ? THEN 1 ELSE 0 END)"
                )

                parameters.extend((pattern, pattern))
                score_parameters.extend((pattern, pattern))

            conditions.append("(" + " OR ".join(word_conditions) + ")")
            score_sql = " + ".join(score_parts)

        if memory_type is not None:
            conditions.append("memory_type = ?")
            parameters.append(memory_type)

        if scope is not None:
            conditions.append("scope = ?")
            parameters.append(scope)

        # A bare "0" cannot stand in as a score: SQLite reads a plain
        # integer in ORDER BY as a column position, so the no-words case
        # has to drop the term rather than rank by nothing.
        if words:
            order = (
                f"({score_sql}) DESC, importance DESC, updated_at DESC, id DESC"
            )
        else:
            order = "importance DESC, updated_at DESC, id DESC"

        sql = f"""
            SELECT *
            FROM memories
            WHERE {" AND ".join(conditions)}
            ORDER BY {order}
            LIMIT ?
        """

        # The ORDER BY placeholders sit between the WHERE ones and LIMIT,
        # so they have to be appended in statement order, not call order.
        parameters.extend(score_parameters)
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