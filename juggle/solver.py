"""CP-SAT solver for placing and splitting work sessions."""

from dataclasses import dataclass
from datetime import date, datetime, time, timedelta
from math import ceil, floor
from time import monotonic

from ortools.sat.python import cp_model

from .planning import (
    PlannedBlock,
    PlanningTask,
    ScheduleOutcome,
    SchedulePlan,
    ScheduleRequest,
    TriageOption,
)


class InfeasibleScheduleError(ValueError):
    """Raised when task effort cannot fit under the hard constraints."""


class ScheduleSearchTimeoutError(TimeoutError):
    """Raised when the solver cannot determine feasibility within its time limit."""


@dataclass(frozen=True)
class _Candidate:
    literal: cp_model.IntVar
    start_slot: int
    end_slot: int
    duration_slots: int
    work_date: date


def _slot_offset(moment: datetime, origin: datetime, slot_minutes: int) -> float:
    return (moment - origin).total_seconds() / (slot_minutes * 60)


def _day_bound(day: date, hour: int, timezone) -> datetime:
    return datetime.combine(day, time(hour=hour, minute=0, tzinfo=timezone))


def _preferred_time_penalty(start_minute: int, target_minute: int) -> int:
    """Prefer a later feasible start over an equally distant early start."""
    offset = start_minute - target_minute
    return offset if offset >= 0 else -2 * offset


def _plan_score(
    request: ScheduleRequest,
    plan: SchedulePlan,
    previous_plan: SchedulePlan | None,
) -> tuple[int, int, int]:
    """Rank feasible schedules by sessions, preference fit, then movement."""
    targets = _task_start_targets(request)
    origin = request.planning_start
    slot = request.slot_minutes
    horizon_end_slot = floor(_slot_offset(request.planning_end, origin, slot))
    old_slots: dict[str, list[tuple[int, int]]] = {}
    if previous_plan is not None:
        for block in previous_plan.blocks:
            old_slots.setdefault(block.task_id, []).append(
                (
                    round(_slot_offset(block.start, origin, slot)),
                    round((block.end - block.start).total_seconds() / (slot * 60)),
                )
            )

    placement = 0
    movement = 0
    for block in plan.blocks:
        start_slot = round(_slot_offset(block.start, origin, slot))
        start_minute = block.start.hour * 60 + block.start.minute
        placement += (
            _preferred_time_penalty(start_minute, targets[block.task_id]) * 10
            + horizon_end_slot - start_slot
        )
        duration_slots = round(
            (block.end - block.start).total_seconds() / (slot * 60)
        )
        if old_slots.get(block.task_id):
            movement += min(
                abs(start_slot - old_start) + abs(duration_slots - old_duration)
                for old_start, old_duration in old_slots[block.task_id]
            )
    return len(plan.blocks), placement, movement


def _task_start_targets(request: ScheduleRequest) -> dict[str, int]:
    """Pack tasks sharing a latest available date backward from the preference."""
    timezone = request.planning_start.tzinfo
    grouped: dict[date, list[PlanningTask]] = {}
    for task in request.tasks:
        due_limit = min(task.due_at, request.planning_end)
        latest_work_date = None
        for window in request.availability:
            segment_start = max(window.start, request.planning_start)
            segment_end = min(window.end, due_limit)
            if segment_end <= segment_start:
                continue
            last_available_instant = segment_end - timedelta(microseconds=1)
            candidate_date = (
                last_available_instant.astimezone(timezone).date()
                if last_available_instant.tzinfo is not None and timezone is not None
                else last_available_instant.date()
            )
            work_start = max(
                segment_start,
                _day_bound(
                    candidate_date,
                    request.profile.earliest_work_hour,
                    timezone,
                ),
            )
            work_end = min(
                segment_end,
                _day_bound(
                    candidate_date,
                    request.profile.latest_work_hour,
                    timezone,
                ),
            )
            if work_end > work_start and (
                latest_work_date is None or candidate_date > latest_work_date
            ):
                latest_work_date = candidate_date
        if latest_work_date is None:
            latest_work_date = (
                task.due_at.astimezone(timezone).date()
                if task.due_at.tzinfo is not None and timezone is not None
                else task.due_at.date()
            )
        grouped.setdefault(latest_work_date, []).append(task)

    first_minute = request.profile.earliest_work_hour * 60
    last_minute = request.profile.latest_work_hour * 60
    preferred_minute = min(
        last_minute,
        max(first_minute, request.profile.preferred_start_hour * 60),
    )
    targets: dict[str, int] = {}
    for tasks in grouped.values():
        ordered = sorted(
            tasks,
            key=lambda task: (
                task.due_at,
                task.grade_weight or 0.0,
                task.title.casefold(),
                task.task_id,
            ),
        )
        next_target = preferred_minute
        for index in range(len(ordered) - 1, -1, -1):
            task = ordered[index]
            target = next_target
            if index < len(ordered) - 1:
                session_minutes = min(
                    task.planning_effort_minutes,
                    request.profile.maximum_session_minutes,
                    request.profile.daily_work_limit_minutes,
                )
                target -= session_minutes + request.minimum_block_gap_minutes
            target = max(first_minute, min(target, last_minute))
            targets[task.task_id] = target
            next_target = target
    return targets


def _overlaps_sleep(
    start: datetime, end: datetime, work_date: date, profile, timezone
) -> bool:
    sleep_days = [work_date]
    if profile.sleep_start_hour > profile.sleep_end_hour:
        sleep_days.append(work_date - timedelta(days=1))
    for sleep_day in sleep_days:
        sleep_start = _day_bound(sleep_day, profile.sleep_start_hour, timezone)
        end_day = (
            sleep_day + timedelta(days=1)
            if profile.sleep_start_hour > profile.sleep_end_hour
            else sleep_day
        )
        sleep_end = _day_bound(end_day, profile.sleep_end_hour, timezone)
        if start < sleep_end and end > sleep_start:
            return True
    return False


def _free_segments(request: ScheduleRequest) -> list[tuple[int, int, date]]:
    """Return contiguous usable slot ranges as (first_slot, end_slot, work_date).

    A slot is usable when it lies inside an availability window and the
    profile's work hours, and outside sleep and fixed commitments.
    """
    slot = request.slot_minutes
    origin = request.planning_start
    profile = request.profile
    horizon_end_slot = floor(_slot_offset(request.planning_end, origin, slot))
    free_segments: list[tuple[int, int, date]] = []
    segment_start: int | None = None
    segment_date: date | None = None
    previous_slot: int | None = None

    def finish_segment(end_slot: int) -> None:
        nonlocal segment_start, segment_date
        if segment_start is not None and segment_date is not None:
            free_segments.append((segment_start, end_slot, segment_date))
        segment_start = None
        segment_date = None

    for slot_index in range(horizon_end_slot):
        start = origin + timedelta(minutes=slot_index * slot)
        end = start + timedelta(minutes=slot)
        work_date = start.date()
        start_minute = start.hour * 60 + start.minute
        end_minute = end.hour * 60 + end.minute
        is_free = (
            start.date() == end.date()
            and start >= request.planning_start
            and end <= request.planning_end
            and start_minute >= profile.earliest_work_hour * 60
            and end_minute <= profile.latest_work_hour * 60
            and any(window.start <= start and end <= window.end for window in request.availability)
            and not any(
                start < item.end and end > item.start
                for item in request.commitments
            )
            and not _overlaps_sleep(start, end, work_date, profile, origin.tzinfo)
        )
        if not is_free:
            finish_segment(slot_index)
            previous_slot = None
            continue
        if (
            segment_start is None
            or segment_date != work_date
            or previous_slot != slot_index - 1
        ):
            finish_segment(slot_index)
            segment_start = slot_index
            segment_date = work_date
        previous_slot = slot_index
    finish_segment(max(horizon_end_slot, 0))
    return free_segments


def _task_slot_window(task: PlanningTask, request: ScheduleRequest) -> tuple[int, int]:
    """Return the [earliest_start_slot, due_end_slot) range a task may use."""
    slot = request.slot_minutes
    origin = request.planning_start
    horizon_end_slot = floor(_slot_offset(request.planning_end, origin, slot))
    due_end_slot = min(horizon_end_slot, floor(_slot_offset(task.due_at, origin, slot)))
    earliest_slot = (
        max(0, ceil(_slot_offset(task.earliest_start, origin, slot)))
        if task.earliest_start is not None else 0
    )
    return earliest_slot, due_end_slot


def _task_day_capacity(
    request: ScheduleRequest,
    segments: list[tuple[int, int, date]],
) -> dict[str, dict[date, int]]:
    """Count free slots each task could use on each date before its deadline."""
    capacity: dict[str, dict[date, int]] = {}
    for task in request.tasks:
        first, last = _task_slot_window(task, request)
        by_day: dict[date, int] = {}
        for seg_first, seg_end, work_date in segments:
            usable = min(seg_end, last) - max(seg_first, first)
            if usable > 0:
                by_day[work_date] = by_day.get(work_date, 0) + usable
        capacity[task.task_id] = by_day
    return capacity


def unschedulable_task_ids(request: ScheduleRequest) -> list[str]:
    """Return tasks with no usable time at all before their deadlines.

    These cannot be helped by deferring other work (for example, a deadline
    that has already passed), so callers should report them separately.
    """
    capacity = _task_day_capacity(request, _free_segments(request))
    return [
        task.task_id for task in request.tasks
        if not any(capacity.get(task.task_id, {}).values())
    ]


_ALLOCATION_OK = "ok"
_ALLOCATION_INFEASIBLE = "infeasible"
_ALLOCATION_UNKNOWN = "unknown"


def _allocate_effort(
    request: ScheduleRequest,
    segments: list[tuple[int, int, date]],
    *,
    time_limit_seconds: float,
    require_full: bool,
    max_total_slots: int | None = None,
) -> tuple[str, dict[str, int]]:
    """Solve a small per-day capacity model for task totals (in slots).

    With ``require_full`` this is a fast relaxation of the exact model: if it
    is infeasible, the exact schedule is infeasible too. Otherwise it picks
    fair reduced totals (maximize the smallest completed share, then total
    work) that respect daily limits, session gaps, and each task's window.
    """
    if time_limit_seconds <= 0:
        return _ALLOCATION_UNKNOWN, {}
    slot = request.slot_minutes
    profile = request.profile
    daily_limit_slots = floor(profile.daily_work_limit_minutes / slot)
    max_session_slots = max(1, floor(profile.maximum_session_minutes / slot))
    gap_slots = ceil(request.minimum_block_gap_minutes / slot)
    capacity = _task_day_capacity(request, segments)
    day_free: dict[date, int] = {}
    day_segments: dict[date, int] = {}
    for seg_first, seg_end, work_date in segments:
        day_free[work_date] = day_free.get(work_date, 0) + seg_end - seg_first
        day_segments[work_date] = day_segments.get(work_date, 0) + 1

    model = cp_model.CpModel()
    totals: dict[str, cp_model.LinearExpr] = {}
    required: dict[str, int] = {}
    day_work: dict[date, list] = {}
    day_sessions: dict[date, list] = {}
    for index, task in enumerate(request.tasks):
        required_slots = ceil(task.planning_effort_minutes / slot)
        required[task.task_id] = required_slots
        terms = []
        for work_date, free in capacity[task.task_id].items():
            upper = min(free, required_slots, daily_limit_slots)
            if upper <= 0:
                continue
            work = model.NewIntVar(0, upper, f"work_{index}_{work_date}")
            terms.append(work)
            day_work.setdefault(work_date, []).append(work)
            if gap_slots and not require_full:
                sessions = model.NewIntVar(0, upper, f"sessions_{index}_{work_date}")
                model.Add(work <= max_session_slots * sessions)
                model.Add(sessions <= work)
                day_sessions.setdefault(work_date, []).append(sessions)
        if not terms:
            return _ALLOCATION_INFEASIBLE, {}
        total = sum(terms)
        totals[task.task_id] = total
        if require_full:
            model.Add(total == required_slots)
        else:
            model.Add(total >= 1)

    for work_date, terms in day_work.items():
        model.Add(sum(terms) <= min(daily_limit_slots, day_free[work_date]))
        sessions = day_sessions.get(work_date)
        if sessions:
            # Each extra session in one free stretch needs a gap after it.
            model.Add(
                sum(terms) + gap_slots * sum(sessions)
                <= day_free[work_date] + gap_slots * day_segments[work_date]
            )

    if not require_full:
        if max_total_slots is not None:
            model.Add(sum(totals.values()) <= max_total_slots)
        ratio = model.NewIntVar(0, 1000, "minimum_share_per_mille")
        for task_id, total in totals.items():
            model.Add(total * 1000 >= ratio * required[task_id])
        total_required = sum(required.values())
        model.Maximize(ratio * (total_required + 1) + sum(totals.values()))

    solver = cp_model.CpSolver()
    solver.parameters.max_time_in_seconds = time_limit_seconds
    solver.parameters.num_search_workers = 1
    status = solver.Solve(model)
    if status == cp_model.INFEASIBLE:
        return _ALLOCATION_INFEASIBLE, {}
    if status not in (cp_model.OPTIMAL, cp_model.FEASIBLE):
        return _ALLOCATION_UNKNOWN, {}
    return _ALLOCATION_OK, {
        task_id: int(solver.Value(total)) for task_id, total in totals.items()
    }


def _greedy_schedule(
    request: ScheduleRequest,
    previous_plan: SchedulePlan | None = None,
) -> SchedulePlan | None:
    """Build a quick deadline-first plan; return None when it needs exact search."""
    slot = request.slot_minutes
    origin = request.planning_start
    profile = request.profile
    horizon_end_slot = floor(_slot_offset(request.planning_end, origin, slot))
    max_session_slots = floor(profile.maximum_session_minutes / slot)
    daily_limit_slots = floor(profile.daily_work_limit_minutes / slot)
    min_session_slots = ceil(profile.minimum_session_minutes / slot)
    session_cap = min(max_session_slots, daily_limit_slots)
    gap_slots = ceil(request.minimum_block_gap_minutes / slot)
    if horizon_end_slot <= 0 or session_cap < 1:
        return None

    # Mark usable time once instead of creating a Boolean variable for every
    # possible start and duration. Contiguous slots become candidate sessions.
    free_segments = _free_segments(request)

    previous_slots: dict[str, list[tuple[int, int]]] = {}
    if previous_plan is not None:
        for block in previous_plan.blocks:
            old_start = round(_slot_offset(block.start, origin, slot))
            old_duration = round(
                (block.end - block.start).total_seconds() / (slot * 60)
            )
            previous_slots.setdefault(block.task_id, []).append(
                (old_start, old_duration)
            )

    occupied_slots: set[int] = set()
    daily_remaining: dict[date, int] = {}
    blocks: list[PlannedBlock] = []
    ordered_tasks = sorted(
        request.tasks,
        key=lambda task: (
            task.due_at,
            -(task.grade_weight or 0.0),
            task.task_id,
        ),
    )
    target_start_minutes = _task_start_targets(request)

    for task in ordered_tasks:
        required_slots = ceil(task.planning_effort_minutes / slot)
        if required_slots <= 0:
            return None
        session_count = ceil(required_slots / session_cap)
        durations = [session_cap] * (session_count - 1)
        durations.append(required_slots - session_cap * (session_count - 1))
        if sum(duration < min_session_slots for duration in durations) > 1:
            return None

        due_end_slot = min(
            horizon_end_slot,
            floor(_slot_offset(task.due_at, origin, slot)),
        )
        earliest_start_slot = (
            ceil(_slot_offset(task.earliest_start, origin, slot))
            if task.earliest_start is not None else 0
        )
        pending_durations = list(durations)
        while pending_durations:
            duration_slots = pending_durations.pop(0)
            choices: list[tuple[tuple[int, int, int], int, date]] = []
            for first_slot, last_slot, work_date in free_segments:
                if daily_remaining.get(work_date, daily_limit_slots) < duration_slots:
                    continue
                first_available_slot = max(first_slot, earliest_start_slot)
                latest_end = min(last_slot, due_end_slot)
                latest_start = latest_end - duration_slots
                for start_slot in range(first_available_slot, latest_start + 1):
                    if any(
                        index in occupied_slots
                        for index in range(
                            start_slot,
                            start_slot + duration_slots + gap_slots,
                        )
                    ):
                        continue
                    start = origin + timedelta(minutes=start_slot * slot)
                    movement = min(
                        (
                            abs(start_slot - old_start)
                            + abs(duration_slots - old_duration)
                            for old_start, old_duration in previous_slots.get(
                                task.task_id, []
                            )
                        ),
                        default=0,
                    )
                    placement_cost = _preferred_time_penalty(
                        start.hour * 60 + start.minute,
                        target_start_minutes[task.task_id],
                    )
                    choices.append(
                        (
                            (placement_cost, movement, horizon_end_slot - start_slot),
                            start_slot,
                            work_date,
                        )
                    )

            if not choices:
                # A long session may not fit any single free stretch even
                # though two shorter ones would. Split while both halves still
                # meet the minimum session length.
                if duration_slots >= 2 * max(1, min_session_slots):
                    first_half = duration_slots // 2
                    pending_durations[:0] = [first_half, duration_slots - first_half]
                    continue
                return None
            _, start_slot, work_date = min(choices)
            end_slot = start_slot + duration_slots
            occupied_slots.update(range(start_slot, end_slot + gap_slots))
            daily_remaining[work_date] = (
                daily_remaining.get(work_date, daily_limit_slots) - duration_slots
            )
            blocks.append(
                PlannedBlock(
                    task_id=task.task_id,
                    title=task.title,
                    start=origin + timedelta(minutes=start_slot * slot),
                    end=origin + timedelta(minutes=end_slot * slot),
                )
            )

    blocks.sort(key=lambda block: (block.start, block.task_id))
    return SchedulePlan(blocks=blocks)


def solve_schedule(
    request: ScheduleRequest,
    max_time_seconds: float = 5.0,
    previous_plan: SchedulePlan | None = None,
    *,
    adapt_effort: bool = False,
) -> SchedulePlan:
    """Try a fast plan, then optimize existing schedules with bounded CP-SAT.

    Adaptive mode gives every task at least one slot, maximizes the minimum
    share of estimated effort completed, then uses remaining time for more work.
    Replans retain a verified greedy fallback if optimization reaches its time
    limit. Every returned plan is checked by the independent verifier.
    """
    if max_time_seconds <= 0:
        raise ValueError("max_time_seconds must be positive")
    if adapt_effort:
        return _solve_adaptive(request, max_time_seconds, previous_plan)
    from .verifier import verify_schedule

    deadline = monotonic() + max_time_seconds
    fallback_plan = None
    fast_plan = _greedy_schedule(request, previous_plan)
    if fast_plan is not None and verify_schedule(request, fast_plan).is_valid:
        if previous_plan is None or not previous_plan.blocks:
            return fast_plan
        fallback_plan = fast_plan
    else:
        if previous_plan is not None:
            packed_plan = _greedy_schedule(request)
            if packed_plan is not None and verify_schedule(request, packed_plan).is_valid:
                fallback_plan = packed_plan
        if fallback_plan is None:
            # A per-day capacity relaxation proves most overloads infeasible
            # in milliseconds, before building the large exact model.
            status, _ = _allocate_effort(
                request,
                _free_segments(request),
                time_limit_seconds=min(1.0, max_time_seconds / 4),
                require_full=True,
            )
            if status == _ALLOCATION_INFEASIBLE:
                raise InfeasibleScheduleError(
                    "Tasks cannot all be placed without violating profile limits, "
                    "availability, deadlines, commitments, or sleep"
                )
    model = cp_model.CpModel()
    slot = request.slot_minutes
    origin = request.planning_start
    horizon_end_slot = floor(_slot_offset(request.planning_end, origin, slot))
    profile = request.profile
    max_session_slots = max(1, floor(profile.maximum_session_minutes / slot))
    min_session_slots = max(1, ceil(profile.minimum_session_minutes / slot))
    daily_limit_slots = floor(profile.daily_work_limit_minutes / slot)
    gap_slots = ceil(request.minimum_block_gap_minutes / slot)

    candidates_by_task: dict[str, list[_Candidate]] = {}
    optional_intervals = []
    daily_work_terms: dict[date, list] = {}
    tasks_by_id = {task.task_id: task for task in request.tasks}
    task_work_terms: dict[str, list] = {}
    required_slots_by_task: dict[str, int] = {}
    target_start_minutes = _task_start_targets(request)

    for task_index, task in enumerate(request.tasks):
        required_slots = ceil(task.planning_effort_minutes / slot)
        required_slots_by_task[task.task_id] = required_slots
        task_candidates: list[_Candidate] = []
        short_literals: list[cp_model.IntVar] = []
        task_work_terms[task.task_id] = []
        task_horizon_end = min(request.planning_end, task.due_at)
        last_day = (task_horizon_end - timedelta(microseconds=1)).date()
        current_day = request.planning_start.date()

        while current_day <= last_day:
            if monotonic() >= deadline:
                if fallback_plan is not None:
                    return fallback_plan
                raise ScheduleSearchTimeoutError(
                    f"CP-SAT exceeded its {max_time_seconds}-second schedule budget"
                )
            day_start = max(
                request.planning_start,
                _day_bound(current_day, profile.earliest_work_hour, origin.tzinfo),
                task.earliest_start or request.planning_start,
            )
            day_end = min(
                request.planning_end,
                _day_bound(current_day, profile.latest_work_hour, origin.tzinfo),
            )

            for window in request.availability:
                segment_start = max(window.start, day_start)
                segment_end = min(window.end, day_end, task.due_at)
                if segment_end <= segment_start:
                    continue

                first_start = max(0, ceil(_slot_offset(segment_start, origin, slot)))
                last_end = min(
                    horizon_end_slot,
                    floor(_slot_offset(segment_end, origin, slot)),
                )
                for duration_slots in range(
                    1, min(max_session_slots, required_slots) + 1
                ):
                    last_start = last_end - duration_slots
                    for start_slot in range(first_start, last_start + 1):
                        end_slot = start_slot + duration_slots
                        start = origin + timedelta(minutes=start_slot * slot)
                        end = origin + timedelta(minutes=end_slot * slot)
                        if _overlaps_sleep(start, end, current_day, profile, origin.tzinfo):
                            continue
                        if any(
                            start < commitment.end and end > commitment.start
                            for commitment in request.commitments
                        ):
                            continue

                        literal = model.NewBoolVar(
                            f"task_{task_index}_candidate_{len(task_candidates)}"
                        )
                        interval = model.NewOptionalIntervalVar(
                            start_slot,
                            duration_slots + gap_slots,
                            end_slot + gap_slots,
                            literal,
                            f"task_{task_index}_interval_{len(task_candidates)}",
                        )
                        candidate = _Candidate(
                            literal=literal,
                            start_slot=start_slot,
                            end_slot=end_slot,
                            duration_slots=duration_slots,
                            work_date=current_day,
                        )
                        task_candidates.append(candidate)
                        optional_intervals.append(interval)
                        work_term = duration_slots * literal
                        task_work_terms[task.task_id].append(work_term)
                        daily_work_terms.setdefault(current_day, []).append(
                            work_term
                        )
                        if duration_slots < min_session_slots:
                            short_literals.append(literal)

            current_day += timedelta(days=1)

        if not task_candidates:
            if fallback_plan is not None:
                return fallback_plan
            raise InfeasibleScheduleError(
                f"No available work session can fit task {task.task_id!r} before its deadline"
            )

        model.Add(sum(task_work_terms[task.task_id]) == required_slots)
        if short_literals:
            # At most one shorter-than-preferred final session per task.
            model.AddAtMostOne(short_literals)
        candidates_by_task[task.task_id] = task_candidates

    if optional_intervals:
        model.AddNoOverlap(optional_intervals)
    for terms in daily_work_terms.values():
        model.Add(sum(terms) <= daily_limit_slots)

    # Keep a stable one-pass objective for first-time plans. During replans,
    # prefer fewer sessions and better time/date placement before preserving
    # old times, so the solver can move existing blocks when that helps.
    session_terms = []
    placement_terms = []
    max_blocks = sum(
        ceil(task.planning_effort_minutes / slot) for task in request.tasks
    )
    max_lower_cost_per_block = 2 * 1439 * 10 + max(0, horizon_end_slot)
    session_weight = max_blocks * max_lower_cost_per_block + 1

    previous_slots: dict[str, list[tuple[int, int]]] = {}
    if previous_plan is not None:
        for old_block in previous_plan.blocks:
            if old_block.task_id in tasks_by_id:
                old_start = round(_slot_offset(old_block.start, origin, slot))
                old_duration = round(
                    (old_block.end - old_block.start).total_seconds()
                    / (slot * 60)
                )
                previous_slots.setdefault(old_block.task_id, []).append(
                    (old_start, old_duration)
                )

    for task_id, candidates in candidates_by_task.items():
        for candidate in candidates:
            start = origin + timedelta(minutes=candidate.start_slot * slot)
            start_minute = start.hour * 60 + start.minute
            placement_penalty = _preferred_time_penalty(
                start_minute, target_start_minutes[task_id]
            )
            session_terms.append(candidate.literal)
            placement_terms.append(
                (
                    placement_penalty * 10
                    + horizon_end_slot - candidate.start_slot
                ) * candidate.literal
            )

    session_count = sum(session_terms)
    placement_objective = sum(placement_terms)
    primary_objective = session_weight * session_count + placement_objective

    def run_with_remaining_time(candidate_model: cp_model.CpModel):
        remaining = deadline - monotonic()
        if remaining <= 0:
            return None, cp_model.UNKNOWN
        candidate_solver = cp_model.CpSolver()
        candidate_solver.parameters.max_time_in_seconds = remaining
        candidate_solver.parameters.num_search_workers = 1
        return candidate_solver, candidate_solver.Solve(candidate_model)

    if previous_slots:
        model.Minimize(session_count)
    else:
        model.Minimize(primary_objective)
    solver, status = run_with_remaining_time(model)
    if solver is None:
        if fallback_plan is not None:
            return fallback_plan
        raise ScheduleSearchTimeoutError(
            f"CP-SAT exceeded its {max_time_seconds}-second schedule budget"
        )
    if status == cp_model.UNKNOWN:
        if fallback_plan is not None:
            return fallback_plan
        raise ScheduleSearchTimeoutError(
            f"CP-SAT could not determine feasibility within its {max_time_seconds}-second schedule budget"
        )
    if status not in (cp_model.OPTIMAL, cp_model.FEASIBLE):
        if fallback_plan is not None:
            return fallback_plan
        raise InfeasibleScheduleError(
            "Tasks cannot all be placed without violating profile limits, "
            "availability, deadlines, commitments, or sleep"
        )

    if previous_slots:
        model.Add(session_count == solver.Value(session_count))
        model.Minimize(placement_objective)
        placement_solver, placement_status = run_with_remaining_time(model)
        if placement_solver is not None and placement_status in (
            cp_model.OPTIMAL, cp_model.FEASIBLE
        ):
            solver = placement_solver

        movement_terms = []
        for task_id, candidates in candidates_by_task.items():
            old_slots = previous_slots.get(task_id, [])
            if not old_slots:
                continue
            for candidate in candidates:
                movement = min(
                    abs(candidate.start_slot - old_start)
                    + abs(candidate.duration_slots - old_duration)
                    for old_start, old_duration in old_slots
                )
                movement_terms.append(movement * candidate.literal)

        if movement_terms and placement_solver is not None and placement_status == cp_model.OPTIMAL:
            model.Add(
                placement_objective == solver.Value(placement_objective)
            )
            movement_objective = sum(movement_terms)
            model.Minimize(movement_objective)
            movement_solver, movement_status = run_with_remaining_time(model)
            if movement_solver is not None and movement_status in (
                cp_model.OPTIMAL, cp_model.FEASIBLE
            ):
                solver = movement_solver

    blocks = []
    for task_id, candidates in candidates_by_task.items():
        task = tasks_by_id[task_id]
        for candidate in candidates:
            if solver.BooleanValue(candidate.literal):
                blocks.append(
                    PlannedBlock(
                        task_id=task_id,
                        title=task.title,
                        start=origin + timedelta(minutes=candidate.start_slot * slot),
                        end=origin + timedelta(minutes=candidate.end_slot * slot),
                    )
                )

    blocks.sort(key=lambda block: (block.start, block.task_id))
    plan = SchedulePlan(blocks=blocks)

    # Verify the generated plan through the independent checker before returning it.
    verification = verify_schedule(request, plan)
    if not verification.is_valid:
        raise RuntimeError(
            "solver produced an invalid schedule: "
            + "; ".join(verification.violations)
        )
    if (
        fallback_plan is not None
        and _plan_score(request, fallback_plan, previous_plan)
        < _plan_score(request, plan, previous_plan)
    ):
        return fallback_plan
    return plan


def _with_task_slots(
    request: ScheduleRequest, totals: dict[str, int]
) -> ScheduleRequest:
    """Return a copy of the request with reduced planning effort per task."""
    slot = request.slot_minutes
    tasks = []
    for task in request.tasks:
        planned = totals[task.task_id] * slot
        if planned < task.planning_effort_minutes:
            task = task.model_copy(
                update={"effort_minutes": planned, "effort_history_minutes": []}
            )
        tasks.append(task)
    return request.model_copy(update={"tasks": tasks})


def _solve_adaptive(
    request: ScheduleRequest,
    max_time_seconds: float,
    previous_plan: SchedulePlan | None,
) -> SchedulePlan:
    """Plan a fair share of every task when full estimates cannot all fit.

    A small per-day capacity model picks reduced totals; the regular solver
    then places those totals. If placement fails (for example, because free
    time is fragmented), the shares are lowered a little and retried.
    """
    deadline = monotonic() + max_time_seconds
    segments = _free_segments(request)
    max_total: int | None = None
    timed_out = False
    for _ in range(6):
        remaining = deadline - monotonic()
        if remaining <= 0:
            timed_out = True
            break
        status, totals = _allocate_effort(
            request,
            segments,
            time_limit_seconds=min(2.0, remaining / 2),
            require_full=False,
            max_total_slots=max_total,
        )
        if status == _ALLOCATION_INFEASIBLE:
            raise InfeasibleScheduleError(
                "Not every task can receive even one session before its deadline"
            )
        if status == _ALLOCATION_UNKNOWN:
            timed_out = True
            break
        reduced = _with_task_slots(request, totals)
        remaining = deadline - monotonic()
        if remaining <= 0:
            timed_out = True
            break
        try:
            return solve_schedule(
                reduced,
                max_time_seconds=max(0.5, remaining / 2),
                previous_plan=previous_plan,
            )
        except InfeasibleScheduleError:
            pass
        except ScheduleSearchTimeoutError:
            timed_out = True
        planned_total = sum(totals.values())
        if planned_total <= len(request.tasks):
            break
        # Give the placement step more slack: plan about 10% less work.
        max_total = max(len(request.tasks), planned_total * 9 // 10)
    if timed_out:
        raise ScheduleSearchTimeoutError(
            f"Could not fit reduced effort within the {max_time_seconds}-second budget"
        )
    raise InfeasibleScheduleError(
        "Reduced effort could not be placed without violating profile limits"
    )


def _adapted_outcome(
    request: ScheduleRequest, plan: SchedulePlan
) -> ScheduleOutcome:
    planned_minutes: dict[str, int] = {}
    for block in plan.blocks:
        planned_minutes[block.task_id] = planned_minutes.get(block.task_id, 0) + int(
            (block.end - block.start).total_seconds() // 60
        )
    adjusted_effort = {
        task.task_id: planned_minutes[task.task_id]
        for task in request.tasks
        if planned_minutes.get(task.task_id, 0) < task.planning_effort_minutes
    }
    return ScheduleOutcome(
        plan=plan,
        adjusted_effort_minutes=adjusted_effort,
    )


def solve_with_triage(
    request: ScheduleRequest,
    max_options: int = 3,
    max_subset_checks: int = 32,
    ungraded_penalty: float = 100.0,
    max_time_seconds: float = 1.0,
    max_plan_time_seconds: float = 5.0,
    max_total_time_seconds: float = 15.0,
    previous_plan: SchedulePlan | None = None,
) -> ScheduleOutcome:
    """Return a full plan or alternatives that defer as few tasks as possible.

    The full schedule uses the fast heuristic and optimizes existing plans
    within the CP-SAT budget.
    When requested, adaptive scheduling reduces planned effort across all tasks
    before triage searches for feasible subsets.
    """
    if max_options < 1 or max_subset_checks < 1:
        raise ValueError("max_options and max_subset_checks must be positive")
    if (
        max_time_seconds <= 0
        or max_plan_time_seconds <= 0
        or max_total_time_seconds <= 0
    ):
        raise ValueError("solver time budgets must be positive")

    # Tasks with no usable time before their deadline (for example, a deadline
    # that already passed) cannot be fixed by deferring anything else. Plan the
    # rest and report these separately instead of blocking the whole schedule.
    blocked = set(unschedulable_task_ids(request))
    if not blocked:
        return _solve_with_triage(
            request, max_options, max_subset_checks, ungraded_penalty,
            max_time_seconds, max_plan_time_seconds, max_total_time_seconds,
            previous_plan,
        )
    blocked_ids = sorted(blocked)
    remaining_tasks = [task for task in request.tasks if task.task_id not in blocked]
    if not remaining_tasks:
        return ScheduleOutcome(
            plan=SchedulePlan(blocks=[]),
            unscheduled_task_ids=blocked_ids,
        )
    outcome = _solve_with_triage(
        request.model_copy(update={"tasks": remaining_tasks}),
        max_options, max_subset_checks, ungraded_penalty,
        max_time_seconds, max_plan_time_seconds, max_total_time_seconds,
        previous_plan,
    )
    blocked_cost = sum(
        float(task.grade_weight) if task.grade_weight is not None else ungraded_penalty
        for task in request.tasks if task.task_id in blocked
    )
    return outcome.model_copy(
        update={
            "unscheduled_task_ids": blocked_ids,
            "triage_options": [
                option.model_copy(
                    update={
                        "deferred_task_ids": sorted(
                            [*option.deferred_task_ids, *blocked_ids]
                        ),
                        "lost_grade_weight": option.lost_grade_weight + blocked_cost,
                    }
                )
                for option in outcome.triage_options
            ],
        }
    )


def _solve_with_triage(
    request: ScheduleRequest,
    max_options: int,
    max_subset_checks: int,
    ungraded_penalty: float,
    max_time_seconds: float,
    max_plan_time_seconds: float,
    max_total_time_seconds: float,
    previous_plan: SchedulePlan | None,
) -> ScheduleOutcome:
    from itertools import combinations

    deadline = monotonic() + max_total_time_seconds
    search_incomplete = False
    try:
        remaining = deadline - monotonic()
        full_budget = min(max_plan_time_seconds, remaining)
        full_plan = solve_schedule(
            request,
            max_time_seconds=full_budget,
            previous_plan=previous_plan,
        )
    except InfeasibleScheduleError:
        full_plan = None
    except ScheduleSearchTimeoutError:
        # A full solve timing out does not mean every reduced workload is
        # infeasible. Use the remaining budget to search for verified options.
        full_plan = None
        search_incomplete = True
    else:
        return ScheduleOutcome(plan=full_plan)

    if request.adapt_effort_to_fit:
        remaining = deadline - monotonic()
        if remaining > 0:
            try:
                adapted_plan = solve_schedule(
                    request,
                    max_time_seconds=min(max_plan_time_seconds, remaining),
                    previous_plan=previous_plan,
                    adapt_effort=True,
                )
            except InfeasibleScheduleError:
                pass
            except ScheduleSearchTimeoutError:
                search_incomplete = True
            else:
                return _adapted_outcome(request, adapted_plan)

        # Even if the optimization search times out or proves the requested
        # shares infeasible, first try one time slot for every task. Deferral
        # is warranted only if that minimum full-task plan also cannot fit.
        minimum_tasks = [
            task.model_copy(
                update={
                    "effort_minutes": request.slot_minutes,
                    "effort_history_minutes": [],
                }
            )
            for task in request.tasks
        ]
        minimum_request = request.model_copy(update={"tasks": minimum_tasks})
        from .verifier import verify_schedule

        minimum_plan = _greedy_schedule(minimum_request, previous_plan)
        if minimum_plan is not None and verify_schedule(
            minimum_request, minimum_plan
        ).is_valid:
            return _adapted_outcome(request, minimum_plan)

        remaining = deadline - monotonic()
        if remaining > 0:
            try:
                minimum_plan = solve_schedule(
                    minimum_request,
                    max_time_seconds=min(max_plan_time_seconds, remaining),
                    previous_plan=previous_plan,
                )
            except (InfeasibleScheduleError, ScheduleSearchTimeoutError):
                minimum_plan = None
            if minimum_plan is not None:
                return _adapted_outcome(request, minimum_plan)

    tasks = request.tasks
    if len(tasks) <= 1:
        return ScheduleOutcome(triage_search_incomplete=search_incomplete)

    def grade_cost(task) -> float:
        return (
            float(task.grade_weight)
            if task.grade_weight is not None
            else ungraded_penalty
        )

    candidates: set[frozenset[str]] = set()
    ordered_tasks = sorted(tasks, key=lambda task: (grade_cost(task), task.task_id))
    prefix_drops: list[frozenset[str]] = []
    for count in range(1, len(tasks)):
        prefix = frozenset(
            task.task_id for task in ordered_tasks[:count]
        )
        candidates.add(prefix)
        prefix_drops.append(prefix)

    if len(tasks) <= 12:
        for count in range(1, len(tasks)):
            candidates.update(
                frozenset(task.task_id for task in group)
                for group in combinations(tasks, count)
            )
    else:
        for task in tasks:
            candidates.add(frozenset({task.task_id}))
        for count in (2, 3):
            if count < len(tasks):
                candidates.update(
                    frozenset(task.task_id for task in group)
                    for group in combinations(ordered_tasks[:16], count)
                )

    ranked_drops = sorted(
        candidates,
        key=lambda dropped: (
            len(dropped),
            sum(grade_cost(task) for task in tasks if task.task_id in dropped),
            tuple(sorted(dropped)),
        ),
    )

    # Prefixes cover increasing deferral sizes even when the full subset list
    # is truncated, so a heavily overloaded board can still find a feasible
    # reduced workload within the bounded checks.
    ordered_candidates = list(dict.fromkeys([*prefix_drops, *ranked_drops]))
    limited_candidates = ordered_candidates[:max_subset_checks]
    if len(ranked_drops) > len(limited_candidates) or len(tasks) > 12:
        search_incomplete = True

    # First try the inexpensive constructive scheduler across the candidate
    # sets. This finds common triage alternatives without spending a CP-SAT
    # timeout on every rejected subset.
    from .verifier import verify_schedule

    quick_plans: dict[frozenset[str], SchedulePlan] = {}
    quick_adjustments: dict[frozenset[str], dict[str, int]] = {}
    fallback_candidates: list[tuple[frozenset[str], ScheduleRequest]] = []
    for dropped in limited_candidates:
        selected = [task for task in tasks if task.task_id not in dropped]
        if not selected:
            continue
        reduced_request = request.model_copy(update={"tasks": selected})
        plan = _greedy_schedule(reduced_request, previous_plan)
        if plan is not None and verify_schedule(reduced_request, plan).is_valid:
            quick_plans[dropped] = plan
        else:
            fallback_candidates.append((dropped, reduced_request))

    if len(quick_plans) < max_options:
        fallback_limit = max(1, min(8, max(4, max_options * 2), max_subset_checks))
        if len(fallback_candidates) > fallback_limit:
            search_incomplete = True

        task_by_id = {task.task_id: task for task in tasks}

        def fallback_priority(item):
            dropped = item[0]
            dropped_tasks = [task_by_id[task_id] for task_id in dropped]
            lost_cost = sum(grade_cost(task) for task in dropped_tasks)
            effort_relieved = sum(
                task.planning_effort_minutes for task in dropped_tasks
            )
            return (
                len(dropped),
                lost_cost / max(effort_relieved, 1),
                lost_cost,
                -effort_relieved,
                tuple(sorted(dropped)),
            )

        fallback_candidates.sort(
            key=fallback_priority
        )
        for dropped, reduced_request in fallback_candidates[:fallback_limit]:
            remaining = deadline - monotonic()
            if remaining <= 0:
                search_incomplete = True
                break
            try:
                plan = solve_schedule(
                    reduced_request,
                    max_time_seconds=min(max_time_seconds, remaining),
                    # Triage needs a feasible preview quickly; skip spending
                    # the small fallback budget optimizing movement from the
                    # old schedule. The verifier still checks every result.
                    previous_plan=None,
                    adapt_effort=request.adapt_effort_to_fit,
                )
            except InfeasibleScheduleError:
                continue
            except ScheduleSearchTimeoutError:
                search_incomplete = True
                continue
            if request.adapt_effort_to_fit:
                reduced_outcome = _adapted_outcome(reduced_request, plan)
                plan = reduced_outcome.plan or plan
                quick_adjustments[dropped] = reduced_outcome.adjusted_effort_minutes
            quick_plans[dropped] = plan

    # Deferring a superset of a workable option only loses more work, so drop
    # dominated alternatives rather than presenting them as real choices.
    feasible_sets = list(quick_plans)
    quick_plans = {
        dropped: plan
        for dropped, plan in quick_plans.items()
        if not any(other < dropped for other in feasible_sets)
    }
    ranked_plans = sorted(
        quick_plans.items(),
        key=lambda item: (
            len(item[0]),
            sum(grade_cost(task) for task in tasks if task.task_id in item[0]),
            tuple(sorted(item[0])),
        ),
    )[:max_options]
    options = []
    for rank, (dropped, plan) in enumerate(ranked_plans, start=1):
        options.append(
            TriageOption(
                rank=rank,
                selected_task_ids=sorted(
                    task.task_id for task in tasks if task.task_id not in dropped
                ),
                deferred_task_ids=sorted(dropped),
                lost_grade_weight=sum(
                    grade_cost(task) for task in tasks if task.task_id in dropped
                ),
                plan=plan,
                adjusted_effort_minutes=quick_adjustments.get(dropped, {}),
            )
        )

    return ScheduleOutcome(
        plan=None,
        triage_options=options,
        triage_search_incomplete=search_incomplete,
    )
