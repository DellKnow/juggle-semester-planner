"""Callable local backend joining document/Canvas intake, storage, and replanning."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date, datetime, tzinfo
from pathlib import Path
from typing import Mapping
from uuid import NAMESPACE_URL, uuid5

from openai import OpenAI

from .canvas_client import CanvasClient
from .canvas_import import CanvasTodoTask
from .documents import MAX_DOCUMENT_BYTES, DocumentError, extract_document_pages
from .extraction import SyllabusExtraction, extract_syllabus
from .planning import ScheduleRequest
from .planner_store import PlannerStore, SourceEvidence
from .planning_pipeline import (
    SyllabusTaskBuild,
    build_schedule_request,
    build_syllabus_tasks,
    save_syllabus_tasks,
)


@dataclass(frozen=True)
class CanvasImportResult:
    imported_task_ids: tuple[str, ...]
    pending: tuple[str, ...]


class JuggleBackend:
    """Local orchestration facade. API credentials are provided by the caller."""

    def __init__(self, planner_store: PlannerStore | None = None, board_store=None) -> None:
        self.planner_store = planner_store or PlannerStore()
        self.board_store = board_store

    def import_syllabus(
        self,
        profile_id: str,
        source: str | Path | bytes,
        client: OpenAI,
        *,
        model: str,
        term_week_one_monday: date | str | None = None,
        reference_year: int | None = None,
        relative_anchors: Mapping[str, date | str] | None = None,
        effort_minutes_by_title: Mapping[str, int] | None = None,
        timezone: tzinfo | None = None,
    ) -> tuple[SyllabusExtraction, SyllabusTaskBuild]:
        """Extract a local syllabus file, preflight its text, and persist safe excerpts."""
        if isinstance(source, bytes):
            source_bytes = source
            file_type = ".pdf"
        else:
            path = Path(source)
            try:
                if path.stat().st_size > MAX_DOCUMENT_BYTES:
                    raise DocumentError("The document exceeds the 10 MB processing limit.")
                source_bytes = path.read_bytes()
                file_type = path.suffix
            except DocumentError:
                raise
            except OSError:
                raise DocumentError("The document could not be read.") from None
        document = extract_document_pages(source_bytes, file_type=file_type)
        extraction = extract_syllabus(document, client, model=model)
        build = build_syllabus_tasks(
            extraction,
            source_bytes=source_bytes,
            term_week_one_monday=term_week_one_monday,
            reference_year=reference_year,
            relative_anchors=relative_anchors,
            effort_minutes_by_title=effort_minutes_by_title,
            timezone=timezone,
        )
        save_syllabus_tasks(self.planner_store, profile_id, build)
        return extraction, build

    def import_canvas_todo(
        self,
        profile_id: str,
        client: CanvasClient | None = None,
        *,
        effort_minutes: Mapping[str, int],
        items: list[CanvasTodoTask] | None = None,
    ) -> CanvasImportResult:
        """Fetch read-only To-do data and persist only allowlisted, redacted task fields."""
        if items is None:
            if client is None:
                raise ValueError("Provide a CanvasClient or already fetched Canvas items.")
            canvas_tasks = client.fetch_todo()
        else:
            canvas_tasks = items
        saved = self.planner_store.load_inputs(profile_id)
        task_map = {task.task_id: task for task in saved.tasks}
        evidence_map = {row.evidence_id: row for row in saved.source_evidence}
        pending: list[str] = []
        imported: list[str] = []
        for item in canvas_tasks:
            if item.due_at is None:
                pending.append(f"{item.title}: Canvas has no due date.")
                continue
            estimate = effort_minutes.get(item.planning_task_id)
            if estimate is None:
                pending.append(f"{item.title}: add an effort estimate to import it.")
                continue
            task = item.to_planning_task(estimate)
            task_map[task.task_id] = task
            evidence_id = str(uuid5(NAMESPACE_URL, f"juggle-canvas-evidence:{task.task_id}"))
            evidence_map[evidence_id] = SourceEvidence(
                evidence_id=evidence_id,
                task_id=task.task_id,
                source_kind="canvas_todo",
                source_reference=task.task_id,
                quote=item.title,
            )
            imported.append(task.task_id)

        self.planner_store.save_inputs(
            profile_id,
            profile=saved.profile,
            tasks=list(task_map.values()),
            availability=saved.availability,
            commitments=saved.commitments,
            source_evidence=list(evidence_map.values()),
        )
        return CanvasImportResult(tuple(imported), tuple(pending))

    def schedule_request(
        self,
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
        return build_schedule_request(
            self.planner_store,
            profile_id,
            planning_start,
            planning_end,
            canvas_tasks=canvas_tasks,
            canvas_effort_minutes=canvas_effort_minutes,
            slot_minutes=slot_minutes,
            minimum_block_gap_minutes=minimum_block_gap_minutes,
            adapt_effort_to_fit=adapt_effort_to_fit,
        )

    def replan(self, request: ScheduleRequest):
        """Generate a verified board schedule or return triage without saving it."""
        if self.board_store is None:
            from ui.board_storage import BoardStore

            self.board_store = BoardStore()
        from ui.replanning import replan_board

        return replan_board(self.board_store, request)
