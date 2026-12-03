"""SQLite persistence for the local schedule board."""

from __future__ import annotations

import sqlite3
from collections.abc import Callable
from contextlib import closing, contextmanager
from pathlib import Path
from typing import Iterator, TypeVar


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
                        task_id TEXT,
                        calibration_key TEXT,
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
                    CREATE TABLE IF NOT EXISTS effort_observations (
                        calibration_key TEXT NOT NULL,
                        task_id TEXT NOT NULL,
                        actual_minutes INTEGER NOT NULL CHECK (actual_minutes > 0),
                        recorded_at TEXT NOT NULL,
                        PRIMARY KEY (calibration_key, task_id)
                    );
                    """
                )
                columns = {row["name"] for row in db.execute("PRAGMA table_info(board_events)")}
                if "task_id" not in columns:
                    db.execute("ALTER TABLE board_events ADD COLUMN task_id TEXT")
                if "calibration_key" not in columns:
                    db.execute("ALTER TABLE board_events ADD COLUMN calibration_key TEXT")
        except (OSError, sqlite3.Error):
            raise BoardStorageError(
                "Could not initialize local schedule storage."
            ) from None

    def _connect(self) -> sqlite3.Connection:
        db = sqlite3.connect(self.path, timeout=10)
        db.row_factory = sqlite3.Row
        return db

    @contextmanager
    def _connection(self) -> Iterator[sqlite3.Connection]:
        db = self._connect()
        try:
            yield db
            db.commit()
        except BaseException:
            db.rollback()
            raise
        finally:
            db.close()

    @staticmethod
    def _event_values(event: dict) -> tuple:
        return (
            event["id"],
            event.get("task_id"),
            event.get("calibration_key"),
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
            "SELECT id, task_id, calibration_key, title, start, end, "
            "event_type, completed, actual_minutes "
            "FROM board_events ORDER BY start, id"
        ).fetchall()
        return [
            {
                "id": row["id"],
                "task_id": row["task_id"],
                "calibration_key": row["calibration_key"],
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
                    has_legacy_events = db.execute(
                        "SELECT 1 FROM board_events LIMIT 1"
                    ).fetchone() is not None
                    if not has_legacy_events:
                        db.executemany(
                            "INSERT INTO board_events "
                            "(id, task_id, calibration_key, title, start, end, "
                            "event_type, completed, actual_minutes) "
                            "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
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
                previous_events = self._read_events(db)
                self._replace_events(db, previous_events, events)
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
                previous_events = [dict(event) for event in current]
                updated, result = operation(current)
                self._replace_events(db, previous_events, updated)
                db.execute(
                    "INSERT OR IGNORE INTO board_metadata (key, value) "
                    "VALUES ('initialized', '1')"
                )
                return self._read_events(db), result
        except sqlite3.Error:
            raise BoardStorageError(
                "Could not save changes to the local schedule board."
            ) from None

    def _replace_events(
        self, db: sqlite3.Connection, previous_events: list[dict], events: list[dict]
    ) -> None:
        db.execute("DELETE FROM board_events")
        db.executemany(
            "INSERT INTO board_events "
            "(id, task_id, calibration_key, title, start, end, "
            "event_type, completed, actual_minutes) "
            "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
            (self._event_values(event) for event in events),
        )
        self._record_newly_completed_tasks(db, previous_events, events)

    @staticmethod
    def _record_newly_completed_tasks(
        db: sqlite3.Connection, previous_events: list[dict], events: list[dict]
    ) -> None:
        """Record total effort only when a task's existing blocks all complete."""
        def grouped(rows: list[dict]) -> dict[tuple[str, str], list[dict]]:
            result: dict[tuple[str, str], list[dict]] = {}
            for event in rows:
                key = event.get("calibration_key")
                task_id = event.get("task_id")
                if key and task_id and event["type"] == "Study":
                    result.setdefault((key, task_id), []).append(event)
            return result

        old_groups = grouped(previous_events)
        new_groups = grouped(events)
        for key, new_group in new_groups.items():
            old_group = old_groups.get(key, [])
            if not old_group or all(event["completed"] for event in old_group):
                continue
            if {event["id"] for event in old_group} != {
                event["id"] for event in new_group
            } or not all(event["completed"] for event in new_group):
                continue
            actual_minutes = sum(
                int(event["actual_minutes"] or 0) for event in new_group
            )
            if actual_minutes <= 0:
                continue
            db.execute(
                "INSERT OR IGNORE INTO effort_observations "
                "(calibration_key, task_id, actual_minutes, recorded_at) "
                "VALUES (?, ?, ?, datetime('now'))",
                (key[0], key[1], actual_minutes),
            )

    def effort_history(self, calibration_key: str) -> list[int]:
        """Return recent observed task totals for a local calibration group."""
        if not calibration_key:
            return []
        try:
            with self._connection() as db:
                rows = db.execute(
                    "SELECT actual_minutes FROM effort_observations "
                    "WHERE calibration_key = ? ORDER BY recorded_at DESC LIMIT 100",
                    (calibration_key,),
                ).fetchall()
            return [int(row["actual_minutes"]) for row in reversed(rows)]
        except sqlite3.Error:
            raise BoardStorageError(
                "Could not load effort calibration history."
            ) from None

    def record_effort_observation(
        self, calibration_key: str, task_id: str, actual_minutes: int
    ) -> None:
        """Store a completed task's total effort once for local calibration."""
        if (
            not calibration_key
            or not task_id
            or isinstance(actual_minutes, bool)
            or not isinstance(actual_minutes, int)
            or actual_minutes <= 0
        ):
            raise BoardStorageError("Effort observation is invalid.")
        try:
            from datetime import datetime, timezone

            with self._connection() as db:
                db.execute(
                    "INSERT OR IGNORE INTO effort_observations "
                    "(calibration_key, task_id, actual_minutes, recorded_at) "
                    "VALUES (?, ?, ?, ?)",
                    (
                        calibration_key,
                        task_id,
                        actual_minutes,
                        datetime.now(timezone.utc).isoformat(),
                    ),
                )
        except sqlite3.Error:
            raise BoardStorageError(
                "Could not save effort calibration history."
            ) from None

    def save_assignment_effort(self, task_id: str, actual_minutes: int) -> None:
        """Save one total actual-time value for a completed assignment atomically."""
        if (
            not isinstance(task_id, str)
            or not task_id
            or isinstance(actual_minutes, bool)
            or not isinstance(actual_minutes, int)
            or actual_minutes <= 0
            or actual_minutes > 100_000
        ):
            raise ValueError("Enter a positive whole number of minutes.")
        try:
            with closing(self._connect()) as db, db:
                db.execute("BEGIN IMMEDIATE")
                current = self._read_events(db)
                linked = [
                    item for item in current
                    if item.get("task_id") == task_id and item["type"] == "Study"
                ]
                if not linked:
                    raise ValueError("No study blocks are linked to this assignment.")
                if not all(item["completed"] for item in linked):
                    raise ValueError("Mark all study blocks done before recording total effort.")
                calibration_keys = {
                    item.get("calibration_key") for item in linked
                    if item.get("calibration_key")
                }
                if len(calibration_keys) > 1:
                    raise ValueError("The assignment has inconsistent calibration data.")

                first_id = min(linked, key=lambda item: (item["start"], item["id"]))["id"]
                updated = [
                    {
                        **item,
                        "actual_minutes": actual_minutes if item["id"] == first_id else None,
                    }
                    if item.get("task_id") == task_id and item["type"] == "Study"
                    else item
                    for item in current
                ]
                self._replace_events(db, current, updated)
                calibration_key = next(iter(calibration_keys), None)
                if calibration_key:
                    db.execute(
                        "INSERT OR IGNORE INTO effort_observations "
                        "(calibration_key, task_id, actual_minutes, recorded_at) "
                        "VALUES (?, ?, ?, datetime('now'))",
                        (calibration_key, task_id, actual_minutes),
                    )
        except ValueError:
            raise
        except sqlite3.Error:
            raise BoardStorageError(
                "Could not save assignment effort."
            ) from None
