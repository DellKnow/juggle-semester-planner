"""SQLite persistence for the local schedule board."""

from __future__ import annotations

import sqlite3
from collections.abc import Callable
from contextlib import closing
from pathlib import Path
from typing import TypeVar


PROJECT_ROOT = Path(__file__).resolve().parents[1]
BOARD_DB_PATH = PROJECT_ROOT / "results" / "board.sqlite3"
Result = TypeVar("Result")


class BoardStorageError(RuntimeError):
    """Safe-to-display failure while loading or saving the local board."""


class BoardStore:
    """Persist one local board, including an intentionally empty board."""

    def __init__(self, path: Path = BOARD_DB_PATH) -> None:
        self.path = Path(path)
        try:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            with closing(self._connect()) as db, db:
                db.executescript(
                    """
                    CREATE TABLE IF NOT EXISTS board_metadata (
                        key TEXT PRIMARY KEY,
                        value TEXT NOT NULL
                    );
                    CREATE TABLE IF NOT EXISTS board_events (
                        id TEXT PRIMARY KEY,
                        title TEXT NOT NULL,
                        start TEXT NOT NULL,
                        end TEXT NOT NULL,
                        event_type TEXT NOT NULL
                            CHECK (event_type IN ('Study', 'Commitment')),
                        completed INTEGER NOT NULL
                            CHECK (completed IN (0, 1)),
                        actual_minutes INTEGER
                            CHECK (actual_minutes IS NULL OR actual_minutes > 0),
                        CHECK (completed = 0 OR event_type = 'Study')
                    );
                    """
                )
        except (OSError, sqlite3.Error):
            raise BoardStorageError(
                "Could not initialize local schedule storage."
            ) from None

    def _connect(self) -> sqlite3.Connection:
        db = sqlite3.connect(self.path, timeout=10)
        db.row_factory = sqlite3.Row
        return db

    @staticmethod
    def _event_values(event: dict) -> tuple:
        return (
            event["id"],
            event["title"],
            event["start"],
            event["end"],
            event["type"],
            int(bool(event["completed"])),
            event.get("actual_minutes"),
        )

    @staticmethod
    def _read_events(db: sqlite3.Connection) -> list[dict]:
        rows = db.execute(
            "SELECT id, title, start, end, event_type, completed, actual_minutes "
            "FROM board_events ORDER BY start, id"
        ).fetchall()
        return [
            {
                "id": row["id"],
                "title": row["title"],
                "start": row["start"],
                "end": row["end"],
                "type": row["event_type"],
                "completed": bool(row["completed"]),
                "actual_minutes": row["actual_minutes"],
            }
            for row in rows
        ]

    def load_or_initialize(self, initial_events: list[dict]) -> list[dict]:
        """Load the saved board, seeding sample events only on first use."""
        try:
            with closing(self._connect()) as db, db:
                db.execute("BEGIN IMMEDIATE")
                initialized = db.execute(
                    "SELECT value FROM board_metadata WHERE key = 'initialized'"
                ).fetchone()
                if initialized is None:
                    db.executemany(
                        "INSERT INTO board_events "
                        "(id, title, start, end, event_type, completed, actual_minutes) "
                        "VALUES (?, ?, ?, ?, ?, ?, ?)",
                        (self._event_values(event) for event in initial_events),
                    )
                    db.execute(
                        "INSERT INTO board_metadata (key, value) "
                        "VALUES ('initialized', '1')"
                    )
                return self._read_events(db)
        except sqlite3.Error:
            raise BoardStorageError(
                "Could not load the local schedule board."
            ) from None

    def save_events(self, events: list[dict]) -> None:
        """Atomically replace the saved board after a successful board action."""
        try:
            with closing(self._connect()) as db, db:
                db.execute("BEGIN IMMEDIATE")
                db.execute("DELETE FROM board_events")
                db.executemany(
                    "INSERT INTO board_events "
                    "(id, title, start, end, event_type, completed, actual_minutes) "
                    "VALUES (?, ?, ?, ?, ?, ?, ?)",
                    (self._event_values(event) for event in events),
                )
                db.execute(
                    "INSERT OR IGNORE INTO board_metadata (key, value) "
                    "VALUES ('initialized', '1')"
                )
        except (OSError, sqlite3.Error, KeyError, TypeError, ValueError):
            raise BoardStorageError(
                "Could not save changes to the local schedule board."
            ) from None

    def load_events(self) -> list[dict]:
        """Return the current persisted schedule."""
        try:
            with closing(self._connect()) as db, db:
                return self._read_events(db)
        except sqlite3.Error:
            raise BoardStorageError("Could not load the local schedule board.") from None

    def mutate(
        self,
        operation: Callable[[list[dict]], tuple[list[dict], Result]],
        expected_event: dict | None = None,
    ) -> tuple[list[dict], Result]:
        """Apply an action to the latest board in a single write transaction."""
        try:
            with closing(self._connect()) as db, db:
                db.execute("BEGIN IMMEDIATE")
                current = self._read_events(db)
                if expected_event is not None:
                    actual = next(
                        (event for event in current if event["id"] == expected_event["id"]),
                        None,
                    )
                    if actual != expected_event:
                        raise ValueError(
                            "This event changed or was deleted in another session. "
                            "Refresh the schedule and try again."
                        )
                updated, result = operation(current)
                db.execute("DELETE FROM board_events")
                db.executemany(
                    "INSERT INTO board_events "
                    "(id, title, start, end, event_type, completed, actual_minutes) "
                    "VALUES (?, ?, ?, ?, ?, ?, ?)",
                    (self._event_values(event) for event in updated),
                )
                db.execute(
                    "INSERT OR IGNORE INTO board_metadata (key, value) "
                    "VALUES ('initialized', '1')"
                )
                return self._read_events(db), result
        except sqlite3.Error:
            raise BoardStorageError(
                "Could not save changes to the local schedule board."
            ) from None
