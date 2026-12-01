"""Deterministic synthetic solver regression bundle and effort uncertainty simulation."""

from __future__ import annotations

import json
import math
import random
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any

from pydantic import BaseModel, ConfigDict, Field

from .planning import (
    AvailabilityWindow,
    FixedCommitment,
    PlanningTask,
    ScheduleRequest,
    ScheduleOutcome,
    SchedulePlan,
    UserProfile,
)
from .solver import ScheduleSearchTimeoutError, solve_with_triage
from .verifier import verify_schedule


PROJECT_ROOT = Path(__file__).resolve().parents[1]
CASE_BUNDLE_PATH = PROJECT_ROOT / "data" / "planner_evaluation_cases.json"
REPORT_PATH = PROJECT_ROOT / "results" / "planner_evaluation.json"


class EvaluationCase(BaseModel):
    model_config = ConfigDict(extra="forbid")

    case_id: int = Field(ge=1)
    scenario: str
    request: ScheduleRequest


def generate_cases(count: int = 40, seed: int = 470) -> list[EvaluationCase]:
    """Create reproducible feasible and overloaded requests with profile variation."""
    rng = random.Random(seed)
    cases: list[EvaluationCase] = []
    for index in range(count):
        case_id = index + 1
        overloaded = index % 5 == 0
        anchor = datetime(2027, 9, 6, 8) + timedelta(days=index % 7)
        planning_end = anchor + timedelta(days=7, hours=14)
        if overloaded:
            availability = [AvailabilityWindow(start=anchor, end=anchor.replace(hour=12))]
            task_count = 4
            effort_values = [120, 120, 120, 120]
        else:
            task_count = 1 + (index % 4)
            effort_values = [rng.choice((45, 60, 75, 90, 120)) for _ in range(task_count)]
            availability = [
                AvailabilityWindow(
                    start=anchor.replace(hour=8) + timedelta(days=day),
                    end=anchor.replace(hour=12) + timedelta(days=day),
                )
                for day in range(6)
            ]

        tasks = []
        for task_index, effort in enumerate(effort_values, 1):
            deadline = anchor + timedelta(days=1 if overloaded else 4 + task_index % 2)
            deadline = deadline.replace(hour=12 if overloaded else 20)
            tasks.append(PlanningTask(
                task_id=f"eval-{case_id}-task-{task_index}",
                title=f"Synthetic case {case_id} task {task_index}",
                effort_minutes=effort,
                due_at=deadline,
                grade_weight=float(10 + task_index * 5),
            ))

        commitments: list[FixedCommitment] = []
        if not overloaded and index % 4 == 1:
            commitment_start = anchor.replace(hour=9) + timedelta(days=2)
            commitments.append(FixedCommitment(
                label="synthetic work shift",
                start=commitment_start,
                end=commitment_start + timedelta(hours=2),
            ))
        profile = UserProfile(
            daily_work_limit_minutes=240 if index % 3 else 300,
            minimum_session_minutes=30,
            maximum_session_minutes=120,
            earliest_work_hour=8,
            latest_work_hour=21,
            preferred_start_hour=8 + index % 4,
        )
        request = ScheduleRequest(
            planning_start=anchor,
            planning_end=planning_end,
            tasks=tasks,
            availability=availability,
            commitments=commitments,
            profile=profile,
            slot_minutes=30,
        )
        cases.append(EvaluationCase(
            case_id=case_id,
            scenario="capacity stress requiring triage" if overloaded else "feasible profile and deadline variation",
            request=request,
        ))
    return cases


def save_case_bundle(path: Path = CASE_BUNDLE_PATH, count: int = 40, seed: int = 470) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "dataset": "Juggle backend planner synthetic regression cases",
        "seed": seed,
        "note": "Synthetic solver fixtures only; no student or Canvas records.",
        "cases": [case.model_dump(mode="json") for case in generate_cases(count, seed)],
    }
    path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")


def load_case_bundle(path: Path = CASE_BUNDLE_PATH) -> list[EvaluationCase]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    return [EvaluationCase.model_validate(item) for item in payload["cases"]]


def _run_cases(cases: list[EvaluationCase]) -> tuple[list[dict[str, Any]], dict[int, SchedulePlan]]:
    rows: list[dict[str, Any]] = []
    feasible_plans: dict[int, SchedulePlan] = {}
    for case in cases:
        try:
            outcome: ScheduleOutcome = solve_with_triage(
                case.request,
                max_options=3,
                max_subset_checks=256,
                max_time_seconds=2.0,
            )
        except ScheduleSearchTimeoutError:
            rows.append({
                "case_id": case.case_id,
                "scenario": case.scenario,
                "result": "search_timeout",
                "verified": False,
                "violations": ["CP-SAT search timed out"],
                "triage_options": 0,
            })
            continue
        if outcome.plan is not None:
            check = verify_schedule(case.request, outcome.plan)
            rows.append({
                "case_id": case.case_id,
                "scenario": case.scenario,
                "result": "scheduled",
                "verified": check.is_valid,
                "violations": check.violations,
                "triage_options": 0,
            })
            if check.is_valid:
                feasible_plans[case.case_id] = outcome.plan
        else:
            verified_options = []
            for option in outcome.triage_options:
                selected = set(option.selected_task_ids)
                reduced = case.request.model_copy(update={
                    "tasks": [task for task in case.request.tasks if task.task_id in selected]
                })
                check = verify_schedule(reduced, option.plan)
                verified_options.append(check.is_valid)
            rows.append({
                "case_id": case.case_id,
                "scenario": case.scenario,
                "result": "triage" if outcome.triage_options else "no_feasible_option",
                "verified": bool(verified_options) and all(verified_options),
                "violations": [],
                "triage_options": len(outcome.triage_options),
                "triage_options_verified": sum(verified_options),
            })
    return rows, feasible_plans


def _simulate_effort(
    cases: list[EvaluationCase],
    plans: dict[int, SchedulePlan],
    *,
    scenarios: int = 1_000,
    seed: int = 470,
) -> dict[str, Any]:
    if scenarios <= 0:
        raise ValueError("scenarios must be positive")
    rng = random.Random(seed)
    by_id = {case.case_id: case for case in cases}
    eligible = sorted(plans)
    if not eligible:
        return {"requested_scenarios": scenarios, "completed_scenarios": 0, "on_time_scenarios": 0, "on_time_rate": 0.0}

    on_time_scenarios = 0
    task_checks = 0
    task_on_time = 0
    for _ in range(scenarios):
        case_id = rng.choice(eligible)
        case = by_id[case_id]
        plan = plans[case_id]
        allocated: dict[str, int] = {}
        for block in plan.blocks:
            allocated[block.task_id] = allocated.get(block.task_id, 0) + int(
                (block.end - block.start).total_seconds() // 60
            )
        scenario_pass = True
        for task in case.request.tasks:
            # Planning effort is treated as a P80 estimate: median actual effort is
            # 75% of estimate with log-space standard deviation 0.35.
            actual = max(15, round(rng.lognormvariate(math.log(task.planning_effort_minutes * 0.75), 0.35) / 15) * 15)
            fits = actual <= allocated.get(task.task_id, 0)
            task_checks += 1
            task_on_time += int(fits)
            scenario_pass = scenario_pass and fits
        on_time_scenarios += int(scenario_pass)
    return {
        "requested_scenarios": scenarios,
        "completed_scenarios": scenarios,
        "on_time_scenarios": on_time_scenarios,
        "on_time_rate": round(on_time_scenarios / scenarios, 4),
        "task_completion_checks": task_checks,
        "task_on_time_rate": round(task_on_time / task_checks, 4) if task_checks else 0.0,
        "effort_model": {
            "planning_estimate_interpretation": "P80",
            "actual_effort_distribution": "lognormal",
            "actual_median_fraction_of_estimate": 0.75,
            "log_space_standard_deviation": 0.35,
            "completion_rule": "actual minutes must fit in that task's scheduled blocks",
            "adaptation_during_schedule": False,
        },
    }


def run_evaluation(
    cases: list[EvaluationCase] | None = None,
    *,
    scenarios: int = 1_000,
    seed: int = 470,
) -> dict[str, Any]:
    cases = cases or load_case_bundle()
    rows, plans = _run_cases(cases)
    return {
        "dataset": "synthetic backend planner regression and effort simulation",
        "seed": seed,
        "case_count": len(cases),
        "scheduled_cases": sum(row["result"] == "scheduled" for row in rows),
        "triage_cases": sum(row["result"] == "triage" for row in rows),
        "verified_cases": sum(bool(row["verified"]) for row in rows),
        "invalid_cases": sum(not row["verified"] for row in rows),
        "triage_options_returned": sum(row.get("triage_options", 0) for row in rows),
        "triage_options_verified": sum(row.get("triage_options_verified", 0) for row in rows),
        "effort_simulation": _simulate_effort(cases, plans, scenarios=scenarios, seed=seed),
        "per_case": rows,
    }


def write_report(report: dict[str, Any], path: Path = REPORT_PATH) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
