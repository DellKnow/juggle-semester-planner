"""Convert source-backed syllabus/Canvas data and saved preferences into solver requests."""

from __future__ import annotations

from datetime import date, datetime, time, tzinfo
from hashlib import sha256
import re
from typing import Mapping
from uuid import NAMESPACE_URL, uuid5

from pydantic import BaseModel, ConfigDict, Field

from .canvas_import import CanvasTodoTask
from .date_resolver import resolve_due_date
from .extraction import SyllabusExtraction
from .planning import PlanningTask, ScheduleRequest
from .planner_store import PlannerStore, SourceEvidence


class PendingSyllabusItem(BaseModel):
    model_config = ConfigDict(extra="forbid")

    title: str
    question: str
    source_quote: str
    page_number: int


class SyllabusTaskBuild(BaseModel):
    model_config = ConfigDict(extra="forbid")

    tasks: list[PlanningTask]
    evidence: list[SourceEvidence]
    pending: list[PendingSyllabusItem]
    effort_assumptions: list[str] = Field(default_factory=list)


_EFFORT_POLICY = {
    "project": 240,
    "quiz": 45,
    "exam": 120,
    "midterm": 120,
    "final": 120,
    "essay": 180,
    "paper": 180,
    "report": 180,
    "homework": 90,
    "assignment": 90,
}


def _due_time(value: str | None) -> tuple[time, bool]:
    if value is None or not value.strip():
        return time(23, 59), True
    value = value.strip().upper().replace(".", "")
    for pattern in ("%H:%M", "%I:%M %p", "%I:%M%p", "%I %p", "%I%p", "%H:%M:%S"):
        try:
            return datetime.strptime(value, pattern).time(), False
        except ValueError:
            continue
    raise ValueError(f"Unsupported syllabus due time: {value!r}")


def build_syllabus_tasks(
    extraction: SyllabusExtraction,
    *,
    source_bytes: bytes,
    term_week_one_monday: date | str | None = None,
    reference_year: int | None = None,
    relative_anchors: Mapping[str, date | str] | None = None,
    effort_minutes_by_title: Mapping[str, int] | None = None,
    timezone: tzinfo | None = None,
) -> SyllabusTaskBuild:
    """Resolve only supported dates and retain short page evidence, never the PDF."""
    source_reference = sha256(source_bytes).hexdigest()
    manual_efforts = effort_minutes_by_title or {}
    tasks: list[PlanningTask] = []
    evidence: list[SourceEvidence] = []
    pending: list[PendingSyllabusItem] = []
    assumptions: list[str] = []

    for item_index, item in enumerate(extraction.deliverables, 1):
        resolution = resolve_due_date(
            item.due_date_expression,
            term_week_one_monday=term_week_one_monday,
            reference_year=reference_year,
            relative_anchors=relative_anchors,
        )
        task_id = str(uuid5(
            NAMESPACE_URL,
            f"juggle-syllabus:{source_reference}:{item.page_number}:{item_index}:{item.title}",
        ))
        evidence_id = str(uuid5(
            NAMESPACE_URL,
            f"juggle-syllabus-evidence:{source_reference}:{item.page_number}:{item_index}:{item.source_quote}",
        ))
        evidence.append(SourceEvidence(
            evidence_id=evidence_id,
            task_id=task_id if resolution.resolved else None,
            source_kind="syllabus_pdf",
            source_reference=source_reference,
            page_number=item.page_number,
            quote=item.source_quote,
        ))
        if not resolution.resolved:
            pending.append(PendingSyllabusItem(
                title=item.title,
                question=resolution.reason or "Please clarify this deadline.",
                source_quote=item.source_quote,
                page_number=item.page_number,
            ))
            continue

        due_clock, assumed_time = _due_time(item.due_time)
        due_at = datetime.combine(resolution.value, due_clock, tzinfo=timezone)
        manual_effort = manual_efforts.get(item.title)
        if manual_effort is not None:
            effort = manual_effort
        else:
            normalized_kind = (item.kind or "").casefold()
            effort = next(
                (minutes for token, minutes in _EFFORT_POLICY.items() if token in normalized_kind),
                90,
            )
            assumptions.append(
                f"{item.title}: {effort} minutes from the default effort policy"
                + ("; due time assumed 23:59" if assumed_time else "")
            )
        if assumed_time and manual_effort is not None:
            assumptions.append(f"{item.title}: due time assumed 23:59")
        title = item.title.strip()
        tasks.append(PlanningTask(
            task_id=task_id,
            title=title,
            course_name=item.course.strip() if item.course and item.course.strip() else None,
            effort_minutes=effort,
            due_at=due_at,
            grade_weight=item.grade_weight,
            calibration_key=f"syllabus:{source_reference[:24]}",
            due_time_assumed=assumed_time,
            effort_estimate_source="user" if manual_effort is not None else "policy",
        ))

    for ambiguity_index, ambiguity in enumerate(extraction.ambiguities, 1):
        evidence_id = str(uuid5(
            NAMESPACE_URL,
            f"juggle-syllabus-ambiguity:{source_reference}:{ambiguity.page_number}:{ambiguity_index}:{ambiguity.source_quote}",
        ))
        evidence.append(SourceEvidence(
            evidence_id=evidence_id,
            source_kind="syllabus_pdf",
            source_reference=source_reference,
            page_number=ambiguity.page_number,
            quote=ambiguity.source_quote,
        ))
        pending.append(PendingSyllabusItem(
            title=ambiguity.item,
            question=ambiguity.issue,
            source_quote=ambiguity.source_quote,
            page_number=ambiguity.page_number,
        ))

    return SyllabusTaskBuild(
        tasks=tasks,
        evidence=evidence,
        pending=pending,
        effort_assumptions=assumptions,
    )


def save_syllabus_tasks(
    store: PlannerStore,
    profile_id: str,
    build: SyllabusTaskBuild,
) -> None:
    """Merge new syllabus items into a profile while keeping other saved inputs."""
    existing = store.load_inputs(profile_id)
    by_id = {task.task_id: task for task in existing.tasks}
    by_id.update({task.task_id: task for task in build.tasks})
    evidence_by_id = {row.evidence_id: row for row in existing.source_evidence}
    evidence_by_id.update({row.evidence_id: row for row in build.evidence})
    store.save_inputs(
        profile_id,
        profile=existing.profile,
        tasks=list(by_id.values()),
        availability=existing.availability,
        commitments=existing.commitments,
        source_evidence=list(evidence_by_id.values()),
    )


def build_schedule_request(
    store: PlannerStore,
    profile_id: str,
    planning_start: datetime,
    planning_end: datetime,
    *,
    canvas_tasks: tuple[CanvasTodoTask, ...] | list[CanvasTodoTask] = (),
    canvas_effort_minutes: Mapping[str, int] | None = None,
    slot_minutes: int = 30,
    minimum_block_gap_minutes: int = 0,
    adapt_effort_to_fit: bool = False,
) -> ScheduleRequest:
    """Load persisted inputs, add privacy-normalized Canvas tasks, validate once."""
    saved = store.load_inputs(profile_id)
    tasks = list(saved.tasks)
    estimates = canvas_effort_minutes or {}
    for canvas_task in canvas_tasks:
        estimate = estimates.get(canvas_task.planning_task_id)
        if estimate is None:
            raise ValueError(
                f"Effort estimate is required for Canvas item {canvas_task.planning_task_id}."
            )
        tasks.append(canvas_task.to_planning_task(estimate))
    return ScheduleRequest(
        planning_start=planning_start,
        planning_end=planning_end,
        tasks=tasks,
        availability=saved.availability,
        commitments=saved.commitments,
        profile=saved.profile,
        slot_minutes=slot_minutes,
        minimum_block_gap_minutes=minimum_block_gap_minutes,
        adapt_effort_to_fit=adapt_effort_to_fit,
    )
