"""Regression tests for overloaded weeks, class study, and past deadlines."""

from datetime import datetime, timedelta
from time import monotonic

from juggle.planning import (
    AvailabilityWindow,
    PlanningTask,
    ScheduleRequest,
    UserProfile,
)
from juggle.solver import solve_with_triage, unschedulable_task_ids
from juggle.verifier import verify_schedule


def dt(value: str) -> datetime:
    return datetime.fromisoformat(value)


def weekday_windows(first: str, days: int) -> list[AvailabilityWindow]:
    start = dt(first)
    windows = []
    for offset in range(days):
        day = start + timedelta(days=offset)
        if day.weekday() < 5:
            windows.append(
                AvailabilityWindow(
                    start=day.replace(hour=11), end=day.replace(hour=21)
                )
            )
    return windows


def planned_minutes(plan, task_id: str) -> int:
    return sum(
        int((block.end - block.start).total_seconds() // 60)
        for block in plan.blocks if block.task_id == task_id
    )


def test_class_study_overload_only_trims_the_crowded_day():
    """One overloaded Friday must not shrink every task to a single slot."""
    profile = UserProfile(
        daily_work_limit_minutes=240,
        minimum_session_minutes=30,
        maximum_session_minutes=120,
        earliest_work_hour=11,
        latest_work_hour=21,
        preferred_start_hour=18,
        sleep_start_hour=23,
        sleep_end_hour=7,
    )
    tasks = [
        PlanningTask(task_id="quiz", title="Quiz", effort_minutes=30, due_at=dt("2027-09-10T23:50")),
        PlanningTask(task_id="contest", title="Contest prep", effort_minutes=90, due_at=dt("2027-09-11T10:00")),
        PlanningTask(task_id="hw", title="HW", effort_minutes=90, due_at=dt("2027-09-14T23:59")),
    ]
    # Two weekly class-study targets whose first week only has Friday left.
    for course in ("CSCI", "MATH"):
        for week_start, week_end in (("2027-09-06", "2027-09-12"), ("2027-09-13", "2027-09-19")):
            tasks.append(
                PlanningTask(
                    task_id=f"class-study:{course}:{week_start}",
                    title=f"Class study: {course}",
                    task_type="class_study",
                    effort_minutes=120,
                    earliest_start=dt(f"{week_start}T00:00"),
                    due_at=dt(f"{week_end}T23:59"),
                )
            )
    request = ScheduleRequest(
        planning_start=dt("2027-09-10T00:00"),
        planning_end=dt("2027-09-20T00:00"),
        tasks=tasks,
        availability=weekday_windows("2027-09-10T00:00", 10),
        profile=profile,
        slot_minutes=15,
        minimum_block_gap_minutes=15,
        adapt_effort_to_fit=True,
    )

    started = monotonic()
    outcome = solve_with_triage(request)
    assert monotonic() - started < 10

    assert outcome.plan is not None
    # Only Friday's four tasks share 240 minutes; everything else stays whole.
    assert set(outcome.adjusted_effort_minutes) <= {
        "quiz", "contest", "class-study:CSCI:2027-09-06", "class-study:MATH:2027-09-06",
    }
    for task_id in ("hw", "class-study:CSCI:2027-09-13", "class-study:MATH:2027-09-13"):
        expected = next(task.effort_minutes for task in tasks if task.task_id == task_id)
        assert planned_minutes(outcome.plan, task_id) == expected
    friday = sum(
        planned_minutes(outcome.plan, task_id)
        for task_id in ("quiz", "contest", "class-study:CSCI:2027-09-06", "class-study:MATH:2027-09-06")
    )
    assert friday == 240
    adjusted = request.model_copy(
        update={
            "tasks": [
                task.model_copy(update={"effort_minutes": outcome.adjusted_effort_minutes[task.task_id]})
                if task.task_id in outcome.adjusted_effort_minutes else task
                for task in tasks
            ]
        }
    )
    assert verify_schedule(adjusted, outcome.plan).is_valid


def test_past_deadlines_are_reported_without_blocking_other_work():
    request = ScheduleRequest(
        planning_start=dt("2027-09-06T00:00"),
        planning_end=dt("2027-09-09T00:00"),
        tasks=[
            PlanningTask(task_id="late", title="Already due", effort_minutes=60, due_at=dt("2027-09-06T07:00")),
            PlanningTask(task_id="essay", title="Essay", effort_minutes=60, due_at=dt("2027-09-08T17:00")),
        ],
        availability=[AvailabilityWindow(start=dt("2027-09-07T09:00"), end=dt("2027-09-07T17:00"))],
    )

    assert unschedulable_task_ids(request) == ["late"]
    outcome = solve_with_triage(request)

    assert outcome.plan is not None
    assert outcome.unscheduled_task_ids == ["late"]
    assert {block.task_id for block in outcome.plan.blocks} == {"essay"}
    assert not outcome.triage_options


def test_triage_options_never_defer_a_superset_of_a_better_option():
    request = ScheduleRequest(
        planning_start=dt("2027-09-06T08:00"),
        planning_end=dt("2027-09-06T18:00"),
        tasks=[
            PlanningTask(task_id=name, title=name, effort_minutes=120, due_at=dt("2027-09-06T17:00"), grade_weight=weight)
            for name, weight in (("a", 40), ("b", 30), ("c", 20))
        ],
        availability=[AvailabilityWindow(start=dt("2027-09-06T09:00"), end=dt("2027-09-06T13:00"))],
        profile=UserProfile(daily_work_limit_minutes=480),
    )

    outcome = solve_with_triage(request)

    deferred_sets = [set(option.deferred_task_ids) for option in outcome.triage_options]
    assert deferred_sets
    for index, first in enumerate(deferred_sets):
        for other_index, other in enumerate(deferred_sets):
            if index != other_index:
                assert not first < other
