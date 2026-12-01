from datetime import timedelta

from juggle.evaluation import _simulate_effort, generate_cases, run_evaluation
from juggle.planning import PlannedBlock, SchedulePlan


def test_evaluation_bundle_has_40_deterministic_cases():
    first = generate_cases()
    second = generate_cases()

    assert len(first) == 40
    assert [case.model_dump(mode="json") for case in first] == [
        case.model_dump(mode="json") for case in second
    ]
    assert sum("triage" in case.scenario for case in first) == 8


def test_overload_case_returns_verified_triage_and_effort_simulation():
    report = run_evaluation([generate_cases()[0]], scenarios=20, seed=470)

    assert report["triage_cases"] == 1
    assert report["verified_cases"] == 1
    assert report["triage_options_verified"] >= 1
    assert report["effort_simulation"]["completed_scenarios"] == 0


def test_effort_simulation_counts_complete_scheduled_cases():
    case = generate_cases()[1]
    cursor = case.request.planning_start
    blocks = []
    for task in case.request.tasks:
        end = cursor + timedelta(minutes=task.planning_effort_minutes)
        blocks.append(PlannedBlock(
            task_id=task.task_id,
            title=task.title,
            start=cursor,
            end=end,
        ))
        cursor = end

    result = _simulate_effort(
        [case], {case.case_id: SchedulePlan(blocks=blocks)}, scenarios=20, seed=470
    )

    assert result["completed_scenarios"] == 20
    assert result["task_completion_checks"] == 20 * len(case.request.tasks)
    assert 0 < result["on_time_rate"] <= 1
