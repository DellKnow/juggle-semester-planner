"""Backend plan/replan orchestration for the persisted board.

This module never calls a language model. Task titles and commitment labels are
opaque data; only typed times, effort, profile limits, and IDs affect solving.
Every plan is independently verified before the SQLite board is changed.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from math import isclose
from uuid import uuid4

from juggle.planning import (
    FixedCommitment,
    PlanningTask,
    PlannedBlock,
    ScheduleOutcome,
    SchedulePlan,
    ScheduleRequest,
    TriageOption,
    VerificationResult,
)
from juggle.solver import solve_with_triage
from juggle.verifier import verify_schedule

from .board_storage import BoardStore


class ReplanningError(ValueError):
    """The replan request or selected alternative failed safety validation."""


@dataclass(frozen=True)
class BoardReplanResult:
    outcome: ScheduleOutcome
    saved: bool
    verification: VerificationResult | None = None
    selected_option: TriageOption | None = None


@dataclass(frozen=True)
class _PreparedReplan:
    request: ScheduleRequest
    original_task_ids: frozenset[str]
    existing_events: list[dict]
    previous_plan: SchedulePlan


def _board_time(value: str, request: ScheduleRequest) -> datetime:
    moment = datetime.fromisoformat(value)
    anchor = request.planning_start
    if moment.utcoffset() is None and anchor.utcoffset() is not None:
        # The current board stores local wall time without a zone. Interpret it
        # in the timezone supplied by this planning request.
        return moment.replace(tzinfo=anchor.tzinfo)
    if moment.utcoffset() is not None and anchor.utcoffset() is None:
        raise ReplanningError(
            "The board and planning request must use compatible timezone data."
        )
    return moment


def _make_request(
    request: ScheduleRequest,
    tasks: list[PlanningTask],
    commitments: list[FixedCommitment],
) -> ScheduleRequest:
    payload = request.model_dump()
    payload["tasks"] = tasks
    payload["commitments"] = commitments
    try:
        return ScheduleRequest.model_validate(payload)
    except ValueError as exc:
        raise ReplanningError(f"Invalid replan inputs: {exc}") from exc


def _prepare(store: BoardStore, request: ScheduleRequest) -> _PreparedReplan:
    events = store.load_events()
    task_ids = frozenset(task.task_id for task in request.tasks)
    by_task: dict[str, list[dict]] = {}
    for event in events:
        task_id = event.get("task_id")
        if task_id:
            by_task.setdefault(task_id, []).append(event)

    # Record completed task totals first so same-course tasks can use this data.
    for task in request.tasks:
        task_events = by_task.get(task.task_id, [])
        if (
            not task_events
            or not task.calibration_key
            or task.task_type != "assignment"
        ):
            continue
        persisted_history = store.effort_history(task.calibration_key)
        history = persisted_history or task.effort_history_minutes
        calibrated = task.model_copy(update={"effort_history_minutes": history})
        completed_minutes = sum(
            int(event.get("actual_minutes") or 0)
            for event in task_events if event["completed"]
        )
        all_blocks_done = all(event["completed"] for event in task_events)
        if (
            (all_blocks_done or completed_minutes >= calibrated.planning_effort_minutes)
            and completed_minutes > 0
        ):
            store.record_effort_observation(
                task.calibration_key, task.task_id, completed_minutes
            )

    active_tasks: list[PlanningTask] = []
    completed_task_ids: set[str] = set()
    for task in request.tasks:
        history = (
            store.effort_history(task.calibration_key)
            if task.calibration_key and task.task_type == "assignment" else []
        )
        calibrated_history = history or task.effort_history_minutes
        calibrated = task.model_copy(
            update={"effort_history_minutes": calibrated_history}
        )
        task_events = by_task.get(task.task_id, [])
        completed_minutes = sum(
            int(event.get("actual_minutes") or 0)
            if task.task_type != "class_study" or event.get("actual_minutes")
            else int(
                (
                    datetime.fromisoformat(event["end"])
                    - datetime.fromisoformat(event["start"])
                ).total_seconds() // 60
            )
            for event in task_events
            if event["completed"]
        )
        estimated_minutes = calibrated.planning_effort_minutes
        all_blocks_done = (
            completed_minutes >= estimated_minutes
            if task.task_type == "class_study"
            else bool(task_events) and all(event["completed"] for event in task_events)
        )
        if all_blocks_done or completed_minutes >= estimated_minutes:
            completed_task_ids.add(task.task_id)
            if task.calibration_key and completed_minutes > 0:
                store.record_effort_observation(
                    task.calibration_key, task.task_id, completed_minutes
                )
            continue

        remaining_minutes = estimated_minutes - completed_minutes
        if completed_minutes:
            calibrated = calibrated.model_copy(
                update={
                    "effort_minutes": remaining_minutes,
                    "effort_history_minutes": [],
                }
            )
        active_tasks.append(calibrated)

    active_ids = {task.task_id for task in active_tasks}
    previous_blocks: list[PlannedBlock] = []
    protected_events: list[dict] = []
    for event in events:
        task_id = event.get("task_id")
        is_class_study = (
            isinstance(task_id, str) and task_id.startswith("class-study:")
        )
        is_active_generated_block = (
            event["type"] == "Study"
            and not event["completed"]
            and (task_id in active_ids or is_class_study)
        )
        if is_active_generated_block:
            if task_id in active_ids:
                previous_blocks.append(
                    PlannedBlock(
                        task_id=task_id,
                        title=event["title"],
                        start=_board_time(event["start"], request),
                        end=_board_time(event["end"], request),
                    )
                )
        else:
            protected_events.append(event)

    commitments = list(request.commitments)
    occupied: set[tuple[datetime, datetime]] = {
        (item.start, item.end) for item in commitments
    }
    for event in protected_events:
        start = _board_time(event["start"], request)
        end = _board_time(event["end"], request)
        interval = (start, end)
        if interval in occupied:
            continue
        occupied.add(interval)
        commitments.append(
            FixedCommitment(
                label=f"board-event:{event['id']}",
                start=start,
                end=end,
            )
        )

    prepared_request = _make_request(request, active_tasks, commitments)
    previous_plan = SchedulePlan(blocks=previous_blocks)
    return _PreparedReplan(
        request=prepared_request,
        original_task_ids=task_ids,
        existing_events=events,
        previous_plan=previous_plan,
    )


def _time_key(value: str | datetime) -> str:
    moment = datetime.fromisoformat(value) if isinstance(value, str) else value
    return moment.isoformat(timespec="minutes")


def _persist_plan(
    store: BoardStore,
    prepared: _PreparedReplan,
    plan: SchedulePlan,
) -> None:
    """Replace pending blocks for requested tasks; keep commitments and history."""
    old_pending: dict[tuple[str, str, str], list[str]] = {}
    remaining_events = []
    for event in prepared.existing_events:
        replaceable = (
            event["type"] == "Study"
            and not event["completed"]
            and (
                event.get("task_id") in prepared.original_task_ids
                or (
                    isinstance(event.get("task_id"), str)
                    and event["task_id"].startswith("class-study:")
                )
            )
        )
        if replaceable:
            key = (
                event["task_id"],
                _time_key(event["start"]),
                _time_key(event["end"]),
            )
            old_pending.setdefault(key, []).append(event["id"])
        else:
            remaining_events.append(event)

    existing_commitment_times = set()
    for event in remaining_events:
        if event["type"] != "Commitment":
            continue
        start = datetime.fromisoformat(event["start"]).replace(tzinfo=None)
        end = datetime.fromisoformat(event["end"]).replace(tzinfo=None)
        existing_commitment_times.add((
            start.isoformat(timespec="minutes"),
            end.isoformat(timespec="minutes"),
        ))
    for commitment in prepared.request.commitments:
        if commitment.label.startswith("board-event:"):
            continue
        start = commitment.start.replace(tzinfo=None)
        end = commitment.end.replace(tzinfo=None)
        interval = (
            start.isoformat(timespec="minutes"),
            end.isoformat(timespec="minutes"),
        )
        if interval in existing_commitment_times:
            continue
        remaining_events.append({
            "id": str(uuid4()),
            "task_id": None,
            "calibration_key": None,
            "title": commitment.label,
            "start": interval[0],
            "end": interval[1],
            "type": "Commitment",
            "completed": False,
            "actual_minutes": None,
        })
        existing_commitment_times.add(interval)

    tasks_by_id = {task.task_id: task for task in prepared.request.tasks}
    for block in plan.blocks:
        task = tasks_by_id.get(block.task_id)
        if task is None:
            raise ReplanningError("The proposed schedule contains an unknown task.")
        # The board UI stores and edits local wall times without offsets.
        # Strip the request timezone only after verification, preserving that
        # local wall clock so the calendar and board actions remain compatible.
        start = block.start.replace(tzinfo=None).isoformat(timespec="minutes")
        end = block.end.replace(tzinfo=None).isoformat(timespec="minutes")
        key = (block.task_id, start, end)
        prior_ids = old_pending.get(key, [])
        event_id = prior_ids.pop() if prior_ids else str(uuid4())
        remaining_events.append(
            {
                "id": event_id,
                "task_id": block.task_id,
                "calibration_key": task.calibration_key,
                "title": task.title,
                "start": start,
                "end": end,
                "type": "Study",
                "completed": False,
                "actual_minutes": None,
            }
        )

    def save_if_unchanged(current: list[dict]) -> tuple[list[dict], None]:
        if current != prepared.existing_events:
            raise ReplanningError(
                "The schedule changed while planning. Refresh it and try again."
            )
        return remaining_events, None

    store.mutate(save_if_unchanged)


def replan_board(
    store: BoardStore,
    request: ScheduleRequest,
    *,
    max_options: int = 3,
    max_subset_checks: int = 32,
    ungraded_penalty: float = 100.0,
    max_time_seconds: float = 1.0,
    max_plan_time_seconds: float = 5.0,
    max_total_time_seconds: float = 15.0,
) -> BoardReplanResult:
    """Generate a new verified schedule and persist it when all tasks fit.

    If the workload is overloaded, return ranked options without changing the
    board. The caller must explicitly apply a selected triage option.
    """
    prepared = _prepare(store, request)
    outcome = solve_with_triage(
        prepared.request,
        max_options=max_options,
        max_subset_checks=max_subset_checks,
        ungraded_penalty=ungraded_penalty,
        max_time_seconds=max_time_seconds,
        max_plan_time_seconds=max_plan_time_seconds,
        max_total_time_seconds=max_total_time_seconds,
        previous_plan=prepared.previous_plan,
    )
    if outcome.plan is None:
        return BoardReplanResult(outcome=outcome, saved=False)

    unscheduled = set(outcome.unscheduled_task_ids)
    if unscheduled - {task.task_id for task in prepared.request.tasks}:
        raise ReplanningError("The solver reported an unknown unscheduled task.")
    if outcome.adjusted_effort_minutes or unscheduled:
        adjusted_tasks = [
            task.model_copy(
                update={
                    "effort_minutes": outcome.adjusted_effort_minutes[task.task_id],
                    "effort_history_minutes": [],
                }
            )
            if task.task_id in outcome.adjusted_effort_minutes
            else task
            for task in prepared.request.tasks
            if task.task_id not in unscheduled
        ]
        prepared = _PreparedReplan(
            request=_make_request(
                prepared.request,
                adjusted_tasks,
                list(prepared.request.commitments),
            ),
            original_task_ids=prepared.original_task_ids,
            existing_events=prepared.existing_events,
            previous_plan=prepared.previous_plan,
        )

    verification = verify_schedule(prepared.request, outcome.plan)
    if not verification.is_valid:
        raise ReplanningError(
            "The generated schedule failed verification; the board was not changed."
        )
    _persist_plan(store, prepared, outcome.plan)
    return BoardReplanResult(
        outcome=outcome,
        saved=True,
        verification=verification,
    )


def apply_triage_option(
    store: BoardStore,
    request: ScheduleRequest,
    option: TriageOption,
    *,
    ungraded_penalty: float = 100.0,
) -> BoardReplanResult:
    """Validate and persist one explicitly selected triage alternative."""
    prepared = _prepare(store, request)
    task_by_id = {task.task_id: task for task in prepared.request.tasks}
    known = set(task_by_id)
    selected = list(option.selected_task_ids)
    deferred = list(option.deferred_task_ids)
    if (
        option.rank < 1
        or not selected
        or len(selected) != len(set(selected))
        or len(deferred) != len(set(deferred))
        or set(selected) & set(deferred)
        or set(selected) | set(deferred) != known
    ):
        raise ReplanningError("The selected triage option does not match current tasks.")

    expected_lost_weight = sum(
        float(task_by_id[task_id].grade_weight)
        if task_by_id[task_id].grade_weight is not None
        else ungraded_penalty
        for task_id in deferred
    )
    if not isclose(option.lost_grade_weight, expected_lost_weight, abs_tol=1e-6):
        raise ReplanningError("The selected triage option has an invalid grade cost.")

    adjusted_effort = option.adjusted_effort_minutes
    if set(adjusted_effort) - set(selected):
        raise ReplanningError(
            "The selected alternative adjusts a task that it also defers."
        )
    selected_tasks = []
    for task_id in selected:
        task = task_by_id[task_id]
        adjusted_minutes = adjusted_effort.get(task_id)
        if adjusted_minutes is not None:
            if (
                isinstance(adjusted_minutes, bool)
                or adjusted_minutes <= 0
                or adjusted_minutes >= task.planning_effort_minutes
            ):
                raise ReplanningError(
                    "The selected alternative contains an invalid effort adjustment."
                )
            task = task.model_copy(
                update={
                    "effort_minutes": adjusted_minutes,
                    "effort_history_minutes": [],
                }
            )
        selected_tasks.append(task)

    selected_request = _make_request(
        prepared.request,
        selected_tasks,
        list(prepared.request.commitments),
    )
    verification = verify_schedule(selected_request, option.plan)
    if not verification.is_valid:
        raise ReplanningError(
            "The selected triage schedule failed verification; the board was not changed."
        )
    _persist_plan(store, prepared, option.plan)
    return BoardReplanResult(
        outcome=ScheduleOutcome(
            plan=option.plan,
            adjusted_effort_minutes=adjusted_effort,
        ),
        saved=True,
        verification=verification,
        selected_option=option,
    )
