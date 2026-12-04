"""Local SQLite persistence for planning inputs and source evidence."""

from __future__ import annotations

import json
import re
import sqlite3
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterator
from uuid import uuid4

from pydantic import BaseModel, ConfigDict, Field

from .planning import AvailabilityWindow, FixedCommitment, PlanningTask, UserProfile


PROJECT_ROOT = Path(__file__).resolve().parents[1]
PLANNER_DB_PATH = PROJECT_ROOT / "results" / "planner.sqlite3"
_PROFILE_ID = re.compile(r"[A-Za-z0-9_.:-]{1,128}\Z")


class PlannerStorageError(RuntimeError):
    """Safe-to-display planner database failure."""


class SourceEvidence(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    evidence_id: str = Field(default_factory=lambda: str(uuid4()), min_length=1, max_length=128)
    task_id: str | None = Field(default=None, max_length=128)
    source_kind: str = Field(min_length=1, max_length=40)
    source_reference: str = Field(min_length=1, max_length=256)
    page_number: int | None = Field(default=None, ge=1)
    quote: str = Field(min_length=1, max_length=400)


class PlanningInputs(BaseModel):
    model_config = ConfigDict(extra="forbid")

    profile: UserProfile
    tasks: list[PlanningTask]
    availability: list[AvailabilityWindow]
    commitments: list[FixedCommitment]
    source_evidence: list[SourceEvidence]


class PlannerStore:
    """Store one or more local planning profiles; no raw source documents or tokens."""

    def __init__(self, path: Path = PLANNER_DB_PATH) -> None:
        self.path = Path(path)
        try:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            with self._connection() as db:
                db.executescript(
                    """
                    CREATE TABLE IF NOT EXISTS planner_profiles (
                        profile_id TEXT PRIMARY KEY,
                        profile_json TEXT NOT NULL,
                        updated_at TEXT NOT NULL
                    );
                    CREATE TABLE IF NOT EXISTS planner_tasks (
                        profile_id TEXT NOT NULL,
                        task_id TEXT NOT NULL,
                        task_json TEXT NOT NULL,
                        PRIMARY KEY (profile_id, task_id)
                    );
                    CREATE TABLE IF NOT EXISTS planner_availability (
                        profile_id TEXT NOT NULL,
                        ordinal INTEGER NOT NULL,
                        window_json TEXT NOT NULL,
                        PRIMARY KEY (profile_id, ordinal)
                    );
                    CREATE TABLE IF NOT EXISTS planner_commitments (
                        profile_id TEXT NOT NULL,
                        commitment_id TEXT NOT NULL,
                        commitment_json TEXT NOT NULL,
                        PRIMARY KEY (profile_id, commitment_id)
                    );
                    CREATE TABLE IF NOT EXISTS planner_source_evidence (
                        profile_id TEXT NOT NULL,
                        evidence_id TEXT NOT NULL,
                        evidence_json TEXT NOT NULL,
                        created_at TEXT NOT NULL,
                        PRIMARY KEY (profile_id, evidence_id)
                    );
                    CREATE TABLE IF NOT EXISTS planner_settings (
                        profile_id TEXT NOT NULL,
                        setting_name TEXT NOT NULL,
                        setting_value TEXT NOT NULL,
                        PRIMARY KEY (profile_id, setting_name)
                    );
                    """
                )
        except (OSError, sqlite3.Error):
            raise PlannerStorageError("Could not initialize local planning storage.") from None

    def _connect(self) -> sqlite3.Connection:
        return sqlite3.connect(self.path, timeout=10)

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
    def _validate_profile_id(profile_id: str) -> None:
        if not isinstance(profile_id, str) or not _PROFILE_ID.fullmatch(profile_id):
            raise PlannerStorageError("Profile ID must be 1–128 letters, digits, or . _ : - characters.")

    def save_inputs(
        self,
        profile_id: str,
        *,
        profile: UserProfile,
        tasks: list[PlanningTask],
        availability: list[AvailabilityWindow],
        commitments: list[FixedCommitment],
        source_evidence: list[SourceEvidence] | None = None,
    ) -> None:
        """Atomically replace a profile's planning inputs after validating all models."""
        self._validate_profile_id(profile_id)
        source_evidence = source_evidence or []
        task_ids = [task.task_id for task in tasks]
        task_id_set = set(task_ids)
        if len(task_ids) != len(set(task_ids)):
            raise PlannerStorageError("Planning task IDs must be unique.")
        if any(item.task_id is not None and item.task_id not in task_id_set for item in source_evidence):
            raise PlannerStorageError("Source evidence refers to a task that is not saved.")
        stamp = datetime.now(timezone.utc).isoformat()
        try:
            with self._connection() as db:
                db.execute(
                    "INSERT INTO planner_profiles VALUES (?, ?, ?) "
                    "ON CONFLICT(profile_id) DO UPDATE SET profile_json=excluded.profile_json, updated_at=excluded.updated_at",
                    (profile_id, profile.model_dump_json(), stamp),
                )
                for table in (
                    "planner_tasks", "planner_availability",
                    "planner_commitments", "planner_source_evidence",
                ):
                    db.execute(f"DELETE FROM {table} WHERE profile_id = ?", (profile_id,))
                db.executemany(
                    "INSERT INTO planner_tasks VALUES (?, ?, ?)",
                    [(profile_id, task.task_id, task.model_dump_json()) for task in tasks],
                )
                db.executemany(
                    "INSERT INTO planner_availability VALUES (?, ?, ?)",
                    [(profile_id, index, item.model_dump_json()) for index, item in enumerate(availability)],
                )
                db.executemany(
                    "INSERT INTO planner_commitments VALUES (?, ?, ?)",
                    [(profile_id, str(index), item.model_dump_json()) for index, item in enumerate(commitments)],
                )
                db.executemany(
                    "INSERT INTO planner_source_evidence VALUES (?, ?, ?, ?)",
                    [(profile_id, item.evidence_id, item.model_dump_json(), stamp) for item in source_evidence],
                )
        except (OSError, sqlite3.Error, TypeError, ValueError):
            raise PlannerStorageError("Could not save the local planning inputs.") from None

    def load_inputs(self, profile_id: str) -> PlanningInputs:
        self._validate_profile_id(profile_id)
        try:
            with self._connection() as db:
                profile_row = db.execute(
                    "SELECT profile_json FROM planner_profiles WHERE profile_id = ?",
                    (profile_id,),
                ).fetchone()
                if profile_row is None:
                    raise PlannerStorageError("The requested planning profile does not exist.")
                task_rows = db.execute(
                    "SELECT task_json FROM planner_tasks WHERE profile_id = ? ORDER BY task_id",
                    (profile_id,),
                ).fetchall()
                availability_rows = db.execute(
                    "SELECT window_json FROM planner_availability WHERE profile_id = ? ORDER BY ordinal",
                    (profile_id,),
                ).fetchall()
                commitment_rows = db.execute(
                    "SELECT commitment_json FROM planner_commitments WHERE profile_id = ? ORDER BY commitment_id",
                    (profile_id,),
                ).fetchall()
                evidence_rows = db.execute(
                    "SELECT evidence_json FROM planner_source_evidence WHERE profile_id = ? ORDER BY created_at, evidence_id",
                    (profile_id,),
                ).fetchall()
            return PlanningInputs(
                profile=UserProfile.model_validate_json(profile_row[0]),
                tasks=[PlanningTask.model_validate_json(row[0]) for row in task_rows],
                availability=[AvailabilityWindow.model_validate_json(row[0]) for row in availability_rows],
                commitments=[FixedCommitment.model_validate_json(row[0]) for row in commitment_rows],
                source_evidence=[SourceEvidence.model_validate_json(row[0]) for row in evidence_rows],
            )
        except PlannerStorageError:
            raise
        except (OSError, sqlite3.Error, ValueError, TypeError):
            raise PlannerStorageError("Could not load the local planning inputs.") from None

    def delete_profile(self, profile_id: str) -> None:
        self._validate_profile_id(profile_id)
        try:
            with self._connection() as db:
                for table in (
                    "planner_source_evidence", "planner_commitments",
                    "planner_availability", "planner_tasks", "planner_settings",
                    "planner_profiles",
                ):
                    db.execute(f"DELETE FROM {table} WHERE profile_id = ?", (profile_id,))
        except sqlite3.Error:
            raise PlannerStorageError("Could not delete the local planning profile.") from None

    def load_setting(self, profile_id: str, setting_name: str) -> str | None:
        self._validate_profile_id(profile_id)
        if setting_name not in {
            "canvas_base_url", "available_from", "available_until",
            "deferred_task_ids", "class_study_plan", "class_study_recurrence",
        }:
            raise PlannerStorageError("The requested local setting is not supported.")
        try:
            with self._connection() as db:
                row = db.execute(
                    "SELECT setting_value FROM planner_settings "
                    "WHERE profile_id = ? AND setting_name = ?",
                    (profile_id, setting_name),
                ).fetchone()
            return row[0] if row is not None else None
        except sqlite3.Error:
            raise PlannerStorageError("Could not load the local setting.") from None

    def save_setting(self, profile_id: str, setting_name: str, setting_value: str) -> None:
        self._validate_profile_id(profile_id)
        if setting_name not in {
            "canvas_base_url", "available_from", "available_until",
            "deferred_task_ids", "class_study_plan", "class_study_recurrence",
        } or not isinstance(setting_value, str):
            raise PlannerStorageError("The requested local setting is not supported.")
        try:
            with self._connection() as db:
                db.execute(
                    "INSERT INTO planner_settings VALUES (?, ?, ?) "
                    "ON CONFLICT(profile_id, setting_name) DO UPDATE "
                    "SET setting_value = excluded.setting_value",
                    (profile_id, setting_name, setting_value),
                )
        except sqlite3.Error:
            raise PlannerStorageError("Could not save the local setting.") from None
