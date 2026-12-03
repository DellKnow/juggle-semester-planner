"""Privacy-first normalization of Canvas To-do API responses.

Only items with type=submitting are accepted. Raw Canvas objects are never
retained. Assignment titles and Canvas IDs stay local-only; default
serialization excludes them.
"""

from __future__ import annotations

import re
from collections.abc import Mapping
from datetime import datetime
from typing import Any, Literal
from uuid import NAMESPACE_URL, uuid4, uuid5

from pydantic import BaseModel, ConfigDict, Field, PositiveInt, model_serializer

from .planning import PlanningTask

MAX_TODO_ITEMS = 2_000
MAX_TITLE_CHARS = 180
MAX_RAW_TITLE_CHARS = 4_096

_CANVAS_ID = re.compile(r"[0-9]{1,20}\Z")
_EMAIL = re.compile(
    r"(?i)\b[A-Z0-9._%+-]+@[A-Z0-9.-]+\.[A-Z]{2,}\b"
)
_US_SSN = re.compile(r"\b\d{3}-\d{2}-\d{4}\b")
_US_PHONE = re.compile(
    r"(?<!\d)(?:\+?1[ .-]?)?(?:\(\d{3}\)|\d{3})[ .-]\d{3}[ .-]\d{4}(?!\d)"
)
_URL = re.compile(r"(?i)\bhttps?://\S+")


def _redact_title(value: Any) -> str:
    """Keep a useful local label while removing common direct identifiers."""
    if not isinstance(value, str):
        raise ValueError("Canvas assignment title must be text.")
    title = value[:MAX_RAW_TITLE_CHARS].strip()
    title = _EMAIL.sub("[email removed]", title)
    title = _US_SSN.sub("[ID removed]", title)
    title = _US_PHONE.sub("[phone removed]", title)
    title = _URL.sub("[link removed]", title)
    title = title[:MAX_TITLE_CHARS].strip()
    return title or "Canvas assignment"


class CanvasTodoTask(BaseModel):
    """Minimal local task record; serialized form is safe to pass to an AI."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    task_id: str = Field(default_factory=lambda: str(uuid4()))
    planning_task_id: str = Field(exclude=True)
    source_course_id: str = Field(exclude=True)
    source_assignment_id: str = Field(exclude=True)
    title: str = Field(exclude=True)
    due_at: datetime | None = Field(exclude=True)
    due_time_assumed: bool = Field(default=False, exclude=True)
    kind: Literal["assignment", "quiz"]
    effort_minutes: PositiveInt | None = None

    @model_serializer(mode="plain")
    def serialize_model_safe_fields(self) -> dict[str, Any]:
        """Never serialize Canvas IDs, titles, profile data, or submission data."""
        return {
            "task_id": self.task_id,
            "kind": self.kind,
        }

    def to_planning_task(self, effort_minutes: int) -> PlanningTask:
        """Build the full local solver input; never serialize it to the model."""
        if self.due_at is None:
            raise ValueError("This Canvas item has no due date and needs clarification.")

        return PlanningTask(
            task_id=self.planning_task_id,
            title=self.title,
            effort_minutes=effort_minutes,
            due_at=self.due_at,
            due_time_assumed=self.due_time_assumed,
            calibration_key=f"canvas:{self.kind}:{self.source_course_id}",
            effort_estimate_source="caller",
        )


def _canonical_canvas_id(value: Any, field_name: str) -> str:
    if isinstance(value, bool):
        raise ValueError(f"Canvas {field_name} must be a numeric ID.")
    if isinstance(value, int):
        raw_id = str(value)
    elif isinstance(value, str):
        raw_id = value.strip()
    else:
        raise ValueError(f"Canvas {field_name} must be a numeric ID.")
    if not _CANVAS_ID.fullmatch(raw_id) or int(raw_id) == 0:
        raise ValueError(f"Canvas {field_name} must be a positive numeric ID.")
    return str(int(raw_id))


def normalize_canvas_todo(items: Any) -> list[CanvasTodoTask]:
    """Allowlist submitting assignments/quizzes from GET /users/self/todo.

    Fields such as user identity, course/assignment URLs, submission bodies,
    grades, comments, and other nested API data are deliberately discarded.
    """
    if not isinstance(items, list):
        raise ValueError("Canvas To-do response must be a JSON list.")
    if len(items) > MAX_TODO_ITEMS:
        raise ValueError("Canvas To-do response exceeds the import size limit.")

    tasks: list[CanvasTodoTask] = []
    seen: set[tuple[str, str, str]] = set()

    for index, item in enumerate(items):
        if not isinstance(item, Mapping):
            raise ValueError(f"Canvas To-do item {index} must be a JSON object.")
        if item.get("type") != "submitting":
            continue

        if isinstance(item.get("assignment"), Mapping):
            resource = item["assignment"]
            kind: Literal["assignment", "quiz"] = "assignment"
        elif isinstance(item.get("quiz"), Mapping):
            resource = item["quiz"]
            kind = "quiz"
        else:
            raise ValueError(
                f"Canvas To-do item {index} has no assignment or quiz object."
            )

        course_id = item.get("course_id") or resource.get("course_id")
        assignment_id = resource.get("id")
        if course_id is None or assignment_id is None:
            raise ValueError(
                f"Canvas To-do item {index} is missing course or assignment ID."
            )

        title_value = resource.get("name") or resource.get("title")
        title = _redact_title(title_value)
        raw_due_at = resource.get("due_at")
        if raw_due_at in ("", None):
            due_at = None
        elif isinstance(raw_due_at, str):
            try:
                due_at = datetime.fromisoformat(
                    raw_due_at.replace("Z", "+00:00")
                )
            except ValueError as exc:
                raise ValueError(
                    f"Canvas To-do item {index} has an invalid due date."
                ) from exc
        else:
            raise ValueError(
                f"Canvas To-do item {index} due_at must be an ISO datetime."
            )

        course_id = _canonical_canvas_id(course_id, "course ID")
        assignment_id = _canonical_canvas_id(assignment_id, "assignment ID")
        source_key = (kind, course_id, assignment_id)
        if source_key in seen:
            continue
        seen.add(source_key)

        tasks.append(
            CanvasTodoTask(
                planning_task_id=str(
                    uuid5(
                        NAMESPACE_URL,
                        f"juggle-canvas:{kind}:{course_id}:{assignment_id}",
                    )
                ),
                source_course_id=course_id,
                source_assignment_id=assignment_id,
                title=title,
                due_at=due_at,
                kind=kind,
            )
        )

    return tasks


def model_safe_payload(tasks: list[CanvasTodoTask]) -> list[dict[str, Any]]:
    """Return pseudonymous task references and item kinds only.

    Exact deadlines, assignment titles, Canvas IDs, and effort remain local.
    """
    return [task.model_dump(mode="json") for task in tasks]
