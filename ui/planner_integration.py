"""UI-facing orchestration for saved planner inputs and verified schedules."""

from __future__ import annotations

from datetime import date, datetime, time, timedelta
from html import escape
import json
import os
from pathlib import Path
from typing import Any
from uuid import NAMESPACE_URL, uuid4, uuid5
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

from dotenv import load_dotenv
from openai import OpenAI, OpenAIError

from juggle.backend import JuggleBackend
from juggle.canvas_client import CanvasClient, CanvasClientError
from juggle.canvas_import import CanvasTodoTask
from juggle.chat_service import SafeCalendarChat, provider_error_message
from juggle.extraction import detect_injection
from juggle.planner_store import PlannerStorageError, PlannerStore
from juggle.planning import (
    AvailabilityWindow,
    FixedCommitment,
    PlanningTask,
    ScheduleRequest,
    TriageOption,
    UserProfile,
)
from ui.board_storage import BoardStorageError, BoardStore
from ui.replanning import ReplanningError, apply_triage_option


ROOT = Path(__file__).resolve().parents[1]
PROFILE_ID = "local"
DEFAULT_MODEL = "gpt-6-luna"
WEEKDAYS = {"Mon": 0, "Tue": 1, "Wed": 2, "Thu": 3, "Fri": 4, "Sat": 5, "Sun": 6}
CLASS_STUDY_RECURRENCES = {
    "Weekly": "weekly",
    "Daily": "daily",
    "One-time": "one_time",
}
CLASS_STUDY_RECURRENCE_LABELS = {
    value: label for label, value in CLASS_STUDY_RECURRENCES.items()
}


class PlannerIntegrationError(ValueError):
    """A safe-to-display planner input or execution error."""


class PlannerIntegration:
    """Connect local inputs, Canvas/syllabus intake, solver, verifier, and board."""

    def __init__(
        self,
        board_store: BoardStore,
        planner_store: PlannerStore | None = None,
        *,
        profile_id: str = PROFILE_ID,
    ) -> None:
        self.planner_store = planner_store or PlannerStore()
        self.backend = JuggleBackend(self.planner_store, board_store)
        self.profile_id = profile_id
        timezone_name = os.getenv("JUGGLE_TIMEZONE", "America/Denver")
        try:
            self.timezone = ZoneInfo(timezone_name)
        except ZoneInfoNotFoundError:
            raise PlannerIntegrationError(
                "JUGGLE_TIMEZONE must be a valid IANA timezone."
            ) from None
        self._ensure_profile()

    def _ensure_profile(self) -> None:
        try:
            self.planner_store.load_inputs(self.profile_id)
        except PlannerStorageError:
            self.planner_store.save_inputs(
                self.profile_id,
                profile=UserProfile(),
                tasks=[],
                availability=[],
                commitments=[],
                source_evidence=[],
            )

    def preference_defaults(self, today: date) -> tuple:
        """Restore the saved profile and weekly availability into the controls."""
        saved = self.planner_store.load_inputs(self.profile_id)
        windows = saved.availability
        profile = saved.profile
        if windows:
            day_labels = {number: label for label, number in WEEKDAYS.items()}
            selected_days = sorted(
                {day_labels[window.start.weekday()] for window in windows},
                key=lambda day: WEEKDAYS[day],
            )
            first_unclipped = min(
                (window for window in windows if window.start.date() > today),
                key=lambda window: window.start,
                default=None,
            )
            last = max(windows, key=lambda window: window.end)
            available_from = (
                self.planner_store.load_setting(self.profile_id, "available_from")
                or (
                    first_unclipped.start.strftime("%H:%M")
                    if first_unclipped is not None
                    else f"{profile.earliest_work_hour:02d}:00"
                )
            )
            available_until = (
                self.planner_store.load_setting(self.profile_id, "available_until")
                or last.end.strftime("%H:%M")
            )
        else:
            selected_days = ["Mon", "Tue", "Wed", "Thu", "Fri"]
            available_from = "08:00"
            available_until = "21:00"
        return (
            today.isoformat(),
            (today + timedelta(days=13)).isoformat(),
            selected_days,
            available_from,
            available_until,
            profile.daily_work_limit_minutes,
            profile.minimum_session_minutes,
            profile.maximum_session_minutes,
            profile.preferred_start_hour,
            profile.sleep_start_hour,
            profile.sleep_end_hour,
        )

    def _load_class_study_plan(self) -> list[dict[str, Any]]:
        raw = self.planner_store.load_setting(
            self.profile_id, "class_study_plan"
        )
        if not raw:
            return []
        try:
            plan = json.loads(raw)
        except (TypeError, json.JSONDecodeError):
            raise PlannerIntegrationError(
                "The saved class study plan is invalid. Re-enter it in Settings."
            ) from None
        if not isinstance(plan, list):
            raise PlannerIntegrationError(
                "The saved class study plan is invalid. Re-enter it in Settings."
            )
        validated = []
        for item in plan:
            minutes = (
                item.get("minutes_per_occurrence", item.get("minutes_per_week"))
                if isinstance(item, dict) else None
            )
            if (
                not isinstance(item, dict)
                or not isinstance(item.get("course"), str)
                or not item["course"].strip()
                or isinstance(minutes, bool)
                or not isinstance(minutes, int)
                or minutes <= 0
            ):
                raise PlannerIntegrationError(
                    "The saved class study plan is invalid. Re-enter it in Settings."
                )
            one_time_id = item.get("one_time_id") or uuid5(
                NAMESPACE_URL,
                f"juggle-class-study-once:{self.profile_id}:{item['course'].casefold()}",
            ).hex
            if not isinstance(one_time_id, str):
                raise PlannerIntegrationError(
                    "The saved class study plan is invalid. Re-enter it in Settings."
                )
            validated.append(
                {
                    "course": item["course"].strip(),
                    "minutes_per_occurrence": minutes,
                    "one_time_id": one_time_id,
                }
            )
        return validated

    def class_study_recurrence(self) -> str:
        """Return the selected recurrence label for the Settings dropdown."""
        stored = self.planner_store.load_setting(
            self.profile_id, "class_study_recurrence"
        ) or "weekly"
        return CLASS_STUDY_RECURRENCE_LABELS.get(stored, "Weekly")

    def class_study_rows(self) -> list[list[Any]]:
        """Return the editable class and per-recurrence study-time rows."""
        return [
            [item["course"], item["minutes_per_occurrence"]]
            for item in self._load_class_study_plan()
        ]

    def save_class_study_plan(self, rows: Any, recurrence: Any) -> str:
        """Save separate recurring study targets for each manually named class."""
        if recurrence not in CLASS_STUDY_RECURRENCES:
            raise PlannerIntegrationError(
                "Choose Weekly, Daily, or One-time for class study recurrence."
            )
        if rows is None:
            rows = []
        if not isinstance(rows, (list, tuple)):
            raise PlannerIntegrationError("Enter class study settings as table rows.")

        plan = []
        seen_courses = set()
        existing_one_time_ids = {
            item["course"].casefold(): item["one_time_id"]
            for item in self._load_class_study_plan()
        }
        for row in rows:
            if not isinstance(row, (list, tuple)) or len(row) < 2:
                raise PlannerIntegrationError(
                    "Each class study row needs a class name and minutes per recurrence."
                )
            raw_course, raw_minutes = row[0], row[1]
            course = raw_course.strip() if isinstance(raw_course, str) else ""
            if not course and raw_minutes in (None, ""):
                continue
            if not course:
                raise PlannerIntegrationError("Enter a class name for each study target.")
            if len(course) > 150:
                raise PlannerIntegrationError("Class names must be 150 characters or fewer.")
            minutes = self._whole_number(raw_minutes, f"Study time for {course}")
            if minutes > 10_000:
                raise PlannerIntegrationError(
                    "Class study time per recurrence must be 10,000 minutes or less."
                )
            key = course.casefold()
            if key in seen_courses:
                raise PlannerIntegrationError(
                    f"Enter only one study target per recurrence for {course}."
                )
            seen_courses.add(key)
            plan.append(
                {
                    "course": course,
                    "minutes_per_occurrence": minutes,
                    "one_time_id": existing_one_time_ids.get(key, uuid4().hex),
                }
            )

        if len(plan) > 100:
            raise PlannerIntegrationError("Enter no more than 100 classes.")
        self.planner_store.save_setting(
            self.profile_id,
            "class_study_plan",
            json.dumps(plan, ensure_ascii=False, separators=(",", ":")),
        )
        recurrence_value = CLASS_STUDY_RECURRENCES[recurrence]
        self.planner_store.save_setting(
            self.profile_id, "class_study_recurrence", recurrence_value
        )
        return (
            f"Saved {recurrence.lower()} study time for {len(plan)} class(es). "
            "This time is scheduled separately from assignment estimates. "
            "Use Replan on Calendar to apply the updated targets."
        )

    def _include_class_study_tasks(
        self, request: ScheduleRequest
    ) -> ScheduleRequest:
        """Generate class-study tasks for each selected recurrence period."""
        study_plan = self._load_class_study_plan()
        if not study_plan:
            return request

        recurrence = self.planner_store.load_setting(
            self.profile_id, "class_study_recurrence"
        ) or "weekly"
        if recurrence not in CLASS_STUDY_RECURRENCE_LABELS:
            raise PlannerIntegrationError(
                "The saved class study recurrence is invalid. Re-enter it in Settings."
            )
        last_day = (request.planning_end - timedelta(microseconds=1)).date()
        tasks = list(request.tasks)
        timezone = request.planning_start.tzinfo
        periods: list[tuple[str, datetime, date]] = []
        if recurrence == "weekly":
            week_start = request.planning_start.date() - timedelta(
                days=request.planning_start.weekday()
            )
            while week_start <= last_day:
                week_end = min(week_start + timedelta(days=6), last_day)
                period_start = datetime.combine(week_start, time.min, timezone)
                period_end = datetime.combine(
                    week_end + timedelta(days=1), time.min, timezone
                )
                if any(
                    window.start < period_end and window.end > period_start
                    for window in request.availability
                ):
                    periods.append(
                        (
                            week_start.isoformat(),
                            period_start,
                            week_end,
                        )
                    )
                week_start += timedelta(days=7)
        elif recurrence == "daily":
            current_day = request.planning_start.date()
            while current_day <= last_day:
                day_start = datetime.combine(current_day, time.min, timezone)
                day_end = day_start + timedelta(days=1)
                if any(
                    window.start < day_end and window.end > day_start
                    for window in request.availability
                ):
                    periods.append((current_day.isoformat(), day_start, current_day))
                current_day += timedelta(days=1)
        else:
            horizon_start = request.planning_start
            horizon_end = request.planning_end
            if any(
                window.start < horizon_end and window.end > horizon_start
                for window in request.availability
            ):
                periods.append(("one-time", horizon_start, last_day))

        if len(periods) * len(study_plan) > 500:
            raise PlannerIntegrationError(
                "This recurrence creates too many class study sessions in the current "
                "planning window. Choose Weekly or shorten the planning window."
            )

        for period_key, earliest_start, due_day in periods:
            due_at = datetime.combine(due_day, time(23, 59), timezone)
            for item in study_plan:
                course = item["course"]
                identity_source = (
                    item["one_time_id"]
                    if recurrence == "one_time"
                    else f"{self.profile_id}:{recurrence}:{course.casefold()}:{period_key}"
                )
                identity = uuid5(
                    NAMESPACE_URL,
                    f"juggle-class-study:{identity_source}",
                )
                tasks.append(
                    PlanningTask(
                        task_id=f"class-study:{identity}",
                        title=f"Class study: {course}",
                        task_type="class_study",
                        course_name=course,
                        effort_minutes=item["minutes_per_occurrence"],
                        earliest_start=earliest_start,
                        due_at=due_at,
                        effort_estimate_source="user",
                    )
                )

        return request.model_copy(update={"tasks": tasks})

    @staticmethod
    def _date(value: Any, label: str) -> date:
        if not isinstance(value, str):
            raise PlannerIntegrationError(f"Enter {label} as YYYY-MM-DD.")
        try:
            return date.fromisoformat(value.strip())
        except ValueError:
            raise PlannerIntegrationError(f"Enter {label} as YYYY-MM-DD.") from None

    @staticmethod
    def _time(value: Any, label: str) -> time:
        if not isinstance(value, str):
            raise PlannerIntegrationError(f"Enter {label} as HH:MM.")
        try:
            return time.fromisoformat(value.strip())
        except ValueError:
            raise PlannerIntegrationError(f"Enter {label} as HH:MM.") from None

    @staticmethod
    def _whole_number(value: Any, label: str, *, minimum: int = 1) -> int:
        if isinstance(value, bool) or value is None:
            raise PlannerIntegrationError(f"{label} must be a whole number.")
        try:
            number = int(value)
            if float(value) != number or number < minimum:
                raise ValueError
            return number
        except (TypeError, ValueError, OverflowError):
            raise PlannerIntegrationError(
                f"{label} must be a whole number of at least {minimum}."
            ) from None

    def _preference_values(
        self,
        start_date: str,
        end_date: str,
        weekdays: list[str] | None,
        available_from: str,
        available_until: str,
        daily_limit: Any,
        minimum_session: Any,
        maximum_session: Any,
        preferred_hour: Any,
        sleep_start_hour: Any,
        sleep_end_hour: Any,
    ) -> tuple[date, date, list[AvailabilityWindow], UserProfile]:
        first = self._date(start_date, "planning start date")
        last = self._date(end_date, "planning end date")
        today = datetime.now(self.timezone).date()
        if first < today:
            raise PlannerIntegrationError("The planning start date cannot be in the past.")
        if last < first:
            raise PlannerIntegrationError("The planning end date must not be before its start date.")
        if (last - first).days > 59:
            raise PlannerIntegrationError("Choose a planning window of 60 days or less.")
        start_clock = self._time(available_from, "available-from time")
        end_clock = self._time(available_until, "available-until time")
        if end_clock <= start_clock:
            raise PlannerIntegrationError("Available-until time must be after available-from time.")

        selected_days = set(weekdays or [])
        if not selected_days or not selected_days <= set(WEEKDAYS):
            raise PlannerIntegrationError("Choose at least one valid availability day.")
        availability = []
        current = first
        selected_weekdays = {WEEKDAYS[day] for day in selected_days}
        now = datetime.now(self.timezone).replace(second=0, microsecond=0)
        while current <= last:
            if current.weekday() in selected_weekdays:
                window_start = datetime.combine(current, start_clock, self.timezone)
                window_end = datetime.combine(current, end_clock, self.timezone)
                if current == today:
                    window_start = max(window_start, now)
                if window_end <= window_start:
                    current += timedelta(days=1)
                    continue
                availability.append(
                    AvailabilityWindow(
                        start=window_start,
                        end=window_end,
                    )
                )
            current += timedelta(days=1)
        if not availability:
            raise PlannerIntegrationError("The selected days contain no availability in this date range.")

        daily = self._whole_number(daily_limit, "Daily study limit")
        minimum = self._whole_number(minimum_session, "Minimum session")
        maximum = self._whole_number(maximum_session, "Maximum session")
        preferred = self._whole_number(preferred_hour, "Preferred start hour", minimum=0)
        sleep_start = self._whole_number(sleep_start_hour, "Sleep start hour", minimum=0)
        sleep_end = self._whole_number(sleep_end_hour, "Sleep end hour", minimum=0)
        if any(hour > 23 for hour in (preferred, sleep_start, sleep_end)):
            raise PlannerIntegrationError("Profile hours must be from 0 through 23.")
        if maximum < minimum:
            raise PlannerIntegrationError(
                "Longest session must be at least as long as the shortest session."
            )
        try:
            profile = UserProfile(
                daily_work_limit_minutes=daily,
                minimum_session_minutes=minimum,
                maximum_session_minutes=maximum,
                earliest_work_hour=start_clock.hour,
                # Round a partial last hour up (21:30 -> 21:59 usable); the
                # availability windows still stop at the exact end time.
                latest_work_hour=min(23, end_clock.hour + (1 if end_clock.minute else 0)),
                preferred_start_hour=preferred,
                sleep_start_hour=sleep_start,
                sleep_end_hour=sleep_end,
            )
        except Exception:
            raise PlannerIntegrationError(
                "Planning settings are inconsistent. Check the availability hours, "
                "session limits, and sleep hours."
            ) from None
        return first, last, availability, profile

    def save_preferences(
        self,
        start_date: str,
        end_date: str,
        weekdays: list[str] | None,
        available_from: str,
        available_until: str,
        daily_limit: Any,
        minimum_session: Any,
        maximum_session: Any,
        preferred_hour: Any,
        sleep_start_hour: Any,
        sleep_end_hour: Any,
    ) -> str:
        _, _, availability, profile = self._preference_values(
            start_date, end_date, weekdays, available_from, available_until,
            daily_limit, minimum_session, maximum_session, preferred_hour,
            sleep_start_hour, sleep_end_hour,
        )
        saved = self.planner_store.load_inputs(self.profile_id)
        self.planner_store.save_inputs(
            self.profile_id,
            profile=profile,
            tasks=saved.tasks,
            availability=availability,
            commitments=saved.commitments,
            source_evidence=saved.source_evidence,
        )
        self.planner_store.save_setting(
            self.profile_id, "available_from", self._time(available_from, "available-from time").strftime("%H:%M")
        )
        self.planner_store.save_setting(
            self.profile_id, "available_until", self._time(available_until, "available-until time").strftime("%H:%M")
        )
        return f"Saved profile and availability locally for {len(availability)} days."

    def canvas_base_url(self) -> str:
        """Return the saved Canvas tenant, with an environment/default fallback."""
        saved = self.planner_store.load_setting(self.profile_id, "canvas_base_url")
        if saved:
            return saved
        return os.getenv("CANVAS_BASE_URL", "https://elearning.mines.edu")

    def save_canvas_base_url(self, base_url: str) -> str:
        """Validate and save only the Canvas origin; access tokens are never stored."""
        try:
            normalized = CanvasClient(base_url, "local-url-validation-token").base_url
        except CanvasClientError as exc:
            raise PlannerIntegrationError(str(exc)) from None
        self.planner_store.save_setting(
            self.profile_id, "canvas_base_url", normalized
        )
        return normalized

    def _ordered_tasks(self) -> list[PlanningTask]:
        saved = self.planner_store.load_inputs(self.profile_id)

        def due_sort_key(task: PlanningTask):
            due_at = task.due_at
            if due_at.tzinfo is None:
                due_at = due_at.replace(tzinfo=self.timezone)
            else:
                due_at = due_at.astimezone(self.timezone)
            return due_at, task.title.casefold(), task.task_id

        return sorted(saved.tasks, key=due_sort_key)

    def _deferred_task_ids(self) -> set[str]:
        raw = self.planner_store.load_setting(self.profile_id, "deferred_task_ids")
        try:
            value = json.loads(raw or "[]")
        except (TypeError, json.JSONDecodeError):
            return set()
        return {item for item in value if isinstance(item, str)} if isinstance(value, list) else set()

    def _save_deferred_task_ids(self, task_ids: set[str]) -> None:
        self.planner_store.save_setting(
            self.profile_id,
            "deferred_task_ids",
            json.dumps(sorted(task_ids)),
        )

    def task_rows(self) -> list[list[str | int]]:
        """Return editable local due dates, times, and effort estimates."""
        deferred_ids = self._deferred_task_ids()
        rows = []
        for task in self._ordered_tasks():
            due_at = task.due_at
            if due_at.tzinfo is not None:
                due_at = due_at.astimezone(self.timezone)
            rows.append([
                f"{task.title} (Deferred)" if task.task_id in deferred_ids else task.title,
                due_at.strftime("%Y-%m-%d"),
                due_at.strftime("%H:%M"),
                task.effort_minutes,
                "Yes" if task.due_time_assumed else "No",
            ])
        return rows

    def task_choices(self) -> list[tuple[str, str]]:
        """Return assignment labels paired with stable IDs for removal controls."""
        ordered = self._ordered_tasks()
        deferred_ids = self._deferred_task_ids()
        labels: dict[str, int] = {}
        rows = []
        for task in ordered:
            due_at = task.due_at
            if due_at.tzinfo is not None:
                due_at = due_at.astimezone(self.timezone)
            deferred_mark = " (Deferred)" if task.task_id in deferred_ids else ""
            label = f"{task.title}{deferred_mark} - due {due_at:%Y-%m-%d}"
            labels[label] = labels.get(label, 0) + 1
            rows.append((label, task.task_id))
        duplicate_labels = {label for label, count in labels.items() if count > 1}
        return [
            (
                f"{label} ({task_id[-8:]})" if label in duplicate_labels else label,
                task_id,
            )
            for (label, task_id) in rows
        ]

    def task_snapshot(self) -> list[dict]:
        """Keep a server-side version for rejecting stale task edits."""
        return [
            task.model_dump(mode="json")
            for task in self._ordered_tasks()
        ]

    def save_task_rows(self, rows: Any, original_snapshot: list[dict]) -> int:
        """Save only explicit local due-date, due-time, and effort edits."""
        saved = self.planner_store.load_inputs(self.profile_id)
        ordered_tasks = self._ordered_tasks()
        current_snapshot = [task.model_dump(mode="json") for task in ordered_tasks]
        if original_snapshot != current_snapshot:
            raise PlannerIntegrationError(
                "Saved assignments changed since this table loaded. Reload the table and try again."
            )
        table = rows.tolist() if hasattr(rows, "tolist") else rows
        if not isinstance(table, list) or len(table) != len(ordered_tasks):
            raise PlannerIntegrationError("Assignment rows changed. Reload the table and try again.")
        expected_rows = self.task_rows()
        updated_tasks = []
        updated_by_id = {}
        for task, row, expected in zip(ordered_tasks, table, expected_rows):
            if hasattr(row, "tolist"):
                row = row.tolist()
            if not isinstance(row, (list, tuple)) or len(row) < 5:
                raise PlannerIntegrationError(
                    "Each assignment needs a due date, due time, and effort estimate."
                )
            if str(row[0]) != expected[0] or str(row[4]) != expected[4]:
                raise PlannerIntegrationError(
                    "Assignment titles and the time-assumed marker are read-only."
                )
            due_date = self._date(row[1], f"due date for {task.title}")
            due_time = self._time(row[2], f"due time for {task.title}")
            effort = self._whole_number(row[3], f"Effort estimate for {task.title}")
            due_changed = (
                str(row[1]) != expected[1] or str(row[2]) != expected[2]
            )
            updates = {}
            if due_changed:
                updates["due_at"] = datetime.combine(
                    due_date, due_time, self.timezone
                )
                updates["due_time_assumed"] = False
            if effort != task.effort_minutes:
                updates["effort_minutes"] = effort
                updates["effort_estimate_source"] = "user"
            updated_by_id[task.task_id] = task.model_copy(update=updates) if updates else task
        updated_tasks = [updated_by_id[task.task_id] for task in saved.tasks]

        self.planner_store.save_inputs(
            self.profile_id,
            profile=saved.profile,
            tasks=updated_tasks,
            availability=saved.availability,
            commitments=saved.commitments,
            source_evidence=saved.source_evidence,
        )
        return len(updated_tasks)

    def remove_commitment(self, event_id: str) -> dict:
        """Remove a fixed calendar commitment and its saved planning constraint."""
        result = self.remove_commitments([event_id])
        result["removed_event_id"] = event_id
        return result

    def remove_commitments(
        self,
        event_ids: list[str],
        *,
        expected_snapshot: list[dict] | None = None,
    ) -> dict:
        """Remove fixed calendar commitments and matching constraints in one pass."""
        if (
            not isinstance(event_ids, list)
            or not event_ids
            or any(not isinstance(event_id, str) or not event_id for event_id in event_ids)
            or len(event_ids) != len(set(event_ids))
        ):
            raise PlannerIntegrationError("Select a calendar commitment to remove.")
        saved = self.planner_store.load_inputs(self.profile_id)
        board_store = self.backend.board_store
        if board_store is None:
            raise PlannerIntegrationError("The schedule board is unavailable.")
        current_events = board_store.load_events()
        event_ids_set = set(event_ids)
        expected_events = {
            item["id"]: item
            for item in current_events
            if item.get("id") in event_ids_set and item.get("type") == "Commitment"
        }
        if set(expected_events) != event_ids_set:
            raise PlannerIntegrationError(
                "One or more calendar commitments no longer exist. Refresh the calendar and try again."
            )
        if expected_snapshot is not None:
            supplied_events = {
                item.get("id"): item
                for item in expected_snapshot
                if isinstance(item, dict)
            }
            if set(supplied_events) != event_ids_set or any(
                supplied_events.get(event_id) != expected_events[event_id]
                for event_id in event_ids_set
            ):
                raise PlannerIntegrationError(
                    "The calendar changed after the preview. Refresh and submit the request again."
                )

        def local_time(value: datetime) -> datetime:
            return value.replace(tzinfo=self.timezone) if value.tzinfo is None else value.astimezone(self.timezone)

        def event_key(event: dict) -> tuple[str, datetime, datetime]:
            try:
                event_start = datetime.fromisoformat(event["start"])
                event_end = datetime.fromisoformat(event["end"])
            except (KeyError, TypeError, ValueError):
                raise PlannerIntegrationError(
                    "A calendar commitment has invalid times and could not be removed."
                ) from None
            return (
                str(event.get("title", "")).strip().casefold(),
                local_time(event_start),
                local_time(event_end),
            )

        selected_keys = {event_key(event) for event in expected_events.values()}
        remaining_keys = {
            event_key(event)
            for event in current_events
            if event.get("type") == "Commitment" and event.get("id") not in event_ids_set
        }
        keys_to_remove = selected_keys - remaining_keys

        def planner_key(item: FixedCommitment) -> tuple[str, datetime, datetime]:
            return (
                item.label.strip().casefold(),
                local_time(item.start),
                local_time(item.end),
            )

        matches = [item for item in saved.commitments if planner_key(item) in keys_to_remove]
        updated_commitments = [item for item in saved.commitments if item not in matches]
        planner_changed = len(updated_commitments) != len(saved.commitments)
        if planner_changed:
            self.planner_store.save_inputs(
                self.profile_id,
                profile=saved.profile,
                tasks=saved.tasks,
                availability=saved.availability,
                commitments=updated_commitments,
                source_evidence=saved.source_evidence,
            )

        def remove_event(events: list[dict]) -> tuple[list[dict], int]:
            if events != current_events:
                raise PlannerIntegrationError(
                    "The calendar changed during removal. Refresh it and try again."
                )
            current_by_id = {item["id"]: item for item in events}
            if any(
                current_by_id.get(event_id) != event
                for event_id, event in expected_events.items()
            ):
                raise PlannerIntegrationError(
                    "A calendar commitment changed during removal. Refresh and try again."
                )
            updated = [item for item in events if item["id"] not in event_ids_set]
            return updated, len(events) - len(updated)

        try:
            board_store.mutate(remove_event)
        except Exception:
            if planner_changed:
                try:
                    self.planner_store.save_inputs(
                        self.profile_id,
                        profile=saved.profile,
                        tasks=saved.tasks,
                        availability=saved.availability,
                        commitments=saved.commitments,
                        source_evidence=saved.source_evidence,
                    )
                except PlannerStorageError:
                    raise PlannerIntegrationError(
                        "Removal could not finish cleanly. Reload the planner and calendar."
                    ) from None
            raise

        if len(event_ids) == 1:
            title = expected_events[event_ids[0]].get("title", "commitment")
            message = f"Removed {title} from Calendar."
        else:
            message = f"Removed {len(event_ids)} commitments from Calendar."
        if saved.tasks:
            try:
                schedule = self.replan_saved_schedule()
            except Exception:
                schedule = {
                    "saved": False,
                    "message": "Automatic replanning failed; use Generate and save schedule.",
                }
            if schedule["saved"]:
                message += " Remaining assignments were replanned and saved."
            else:
                message += (
                    " The remaining schedule was not rebuilt. " + schedule["message"]
                )
        elif planner_changed:
            message += (
                " Its saved planning constraint was also removed."
                if len(event_ids) == 1
                else " Their saved planning constraints were also removed."
            )
        return {
            "removed_event_ids": event_ids,
            "removed_planner_commitments": len(matches),
            "message": message,
        }

    def remove_assignment(self, task_id: str) -> dict:
        """Remove one saved assignment and all of its linked study blocks."""
        return self.remove_assignments([task_id])

    def remove_assignments(self, task_ids: list[str]) -> dict:
        """Remove selected assignments together, then replan the remaining work once."""
        if (
            not isinstance(task_ids, list)
            or not task_ids
            or any(not isinstance(task_id, str) or not task_id for task_id in task_ids)
            or len(task_ids) != len(set(task_ids))
        ):
            raise PlannerIntegrationError("Select one or more assignments to remove.")
        requested_ids = set(task_ids)
        saved = self.planner_store.load_inputs(self.profile_id)
        tasks_by_id = {task.task_id: task for task in saved.tasks}
        missing_ids = requested_ids - set(tasks_by_id)
        if missing_ids:
            raise PlannerIntegrationError(
                "One or more selected assignments are no longer saved. Reload the list and try again."
            )
        board_store = self.backend.board_store
        if board_store is None:
            raise PlannerIntegrationError("The schedule board is unavailable.")

        updated_tasks = [
            item for item in saved.tasks if item.task_id not in requested_ids
        ]
        updated_evidence = [
            item for item in saved.source_evidence
            if item.task_id not in requested_ids
        ]
        current_events = board_store.load_events()
        self.planner_store.save_inputs(
            self.profile_id,
            profile=saved.profile,
            tasks=updated_tasks,
            availability=saved.availability,
            commitments=saved.commitments,
            source_evidence=updated_evidence,
        )
        self._save_deferred_task_ids(self._deferred_task_ids() - requested_ids)

        def remove_linked_blocks(events: list[dict]) -> tuple[list[dict], int]:
            if events != current_events:
                raise PlannerIntegrationError(
                    "The board changed during removal. Refresh it and try again."
                )
            remaining = [
                event for event in events
                if not (
                    event["type"] == "Study"
                    and event.get("task_id") in requested_ids
                )
            ]
            return remaining, len(events) - len(remaining)

        try:
            _, removed_blocks = board_store.mutate(remove_linked_blocks)
        except Exception:
            try:
                self.planner_store.save_inputs(
                    self.profile_id,
                    profile=saved.profile,
                    tasks=saved.tasks,
                    availability=saved.availability,
                    commitments=saved.commitments,
                    source_evidence=saved.source_evidence,
                )
            except PlannerStorageError:
                raise PlannerIntegrationError(
                    "Removal could not finish cleanly. Reload saved assignments and the board."
                ) from None
            raise

        message = (
            f"Removed {len(requested_ids)} assignment(s) and "
            f"{removed_blocks} scheduled study block(s)."
        )
        if not updated_tasks:
            message += " No saved assignments remain."
        else:
            try:
                schedule = self.replan_saved_schedule()
            except Exception:
                schedule = {
                    "saved": False,
                    "message": "Automatic replanning failed; use Generate and save schedule.",
                }
            if schedule["saved"]:
                message += " The remaining assignments were replanned and saved."
            else:
                message += (
                    " Remaining assignments are still saved; the schedule was not rebuilt. "
                    + schedule["message"]
                )
        return {
            "removed_assignments": len(requested_ids),
            "removed_blocks": removed_blocks,
            "message": message,
        }

    def fetch_canvas_todo(self, base_url: str, access_token: str) -> list[CanvasTodoTask]:
        return CanvasClient(base_url, access_token).fetch_todo()

    def canvas_rows(self, tasks: list[CanvasTodoTask]) -> list[list[str | int]]:
        rows = []
        for task in tasks:
            due = "No due date"
            if task.due_at is not None:
                moment = task.due_at
                if moment.tzinfo is not None:
                    moment = moment.astimezone(self.timezone)
                due = moment.strftime("%Y-%m-%d %H:%M")
            rows.append([
                task.source_course_id,
                task.kind.title(),
                task.title,
                due,
                90,
            ])
        return rows

    def import_canvas_rows(
        self,
        tasks: list[CanvasTodoTask],
        rows: Any,
    ) -> tuple[int, list[str]]:
        table = rows.tolist() if hasattr(rows, "tolist") else rows
        if not isinstance(table, list) or len(table) != len(tasks):
            raise PlannerIntegrationError("Canvas rows changed. Load To-do items again and retry.")
        expected_rows = self.canvas_rows(tasks)
        estimates = {}
        importable_items = []
        pending = []
        for task, row, expected in zip(tasks, table, expected_rows):
            if hasattr(row, "tolist"):
                row = row.tolist()
            if not isinstance(row, (list, tuple)) or len(row) < 5:
                raise PlannerIntegrationError(
                    "Each Canvas row needs an assignment, due date, and effort estimate."
                )
            if any(str(row[index]) != str(expected[index]) for index in range(3)):
                raise PlannerIntegrationError(
                    "Canvas course, type, and assignment fields are read-only. Reload Canvas to restore them."
                )
            estimates[task.planning_task_id] = self._whole_number(
                row[4], f"Effort estimate for {task.title}"
            )
            raw_due = str(row[3]).strip()
            if raw_due.casefold() in {"", "no due date", "none", "null"}:
                pending.append(f"{task.title}: enter its due date to add it to the planner.")
                continue
            try:
                due_at = datetime.strptime(raw_due, "%Y-%m-%d %H:%M")
                due_time_assumed = False
            except ValueError:
                try:
                    due_date = date.fromisoformat(raw_due)
                except ValueError:
                    raise PlannerIntegrationError(
                        f"Due date for {task.title} must be YYYY-MM-DD or YYYY-MM-DD HH:MM."
                    ) from None
                due_at = datetime.combine(due_date, time(23, 59))
                due_time_assumed = True
            importable_items.append(task.model_copy(update={
                "due_at": due_at.replace(tzinfo=self.timezone),
                "due_time_assumed": due_time_assumed,
            }))

        result = self.backend.import_canvas_todo(
            self.profile_id, items=importable_items, effort_minutes=estimates
        )
        return len(result.imported_task_ids), [*pending, *result.pending]

    def import_canvas_and_replan(
        self,
        tasks: list[CanvasTodoTask],
        rows: Any,
    ) -> tuple[int, list[str], dict]:
        """Import Canvas tasks and refresh the board when saved availability allows it."""
        count, pending = self.import_canvas_rows(tasks, rows)
        if not count:
            return count, pending, {
                "saved": False,
                "message": "No Canvas assignments with both a due date and effort estimate were imported.",
            }
        imported_ids = {task.planning_task_id for task in tasks}
        stored = self.planner_store.load_inputs(self.profile_id)
        imported = [task for task in stored.tasks if task.task_id in imported_ids]
        latest_due = max(
            (
                task.due_at.astimezone(self.timezone).date()
                if task.due_at.tzinfo is not None else task.due_at.date()
                for task in imported
            ),
            default=None,
        )
        schedule = self._replan_saved_tasks(through=latest_due)
        return count, pending, schedule

    def import_syllabus(self, source: str | Path):
        load_dotenv(ROOT / ".env", override=False)
        if not os.getenv("OPENAI_API_KEY", "").strip():
            raise PlannerIntegrationError(
                "Set OPENAI_API_KEY in .env or the environment to import a syllabus."
            )
        model = os.getenv(
            "JUGGLE_EXTRACTION_MODEL",
            os.getenv("JUGGLE_CHAT_MODEL", DEFAULT_MODEL),
        ).strip()
        if not model:
            raise PlannerIntegrationError("JUGGLE_EXTRACTION_MODEL must not be empty.")
        try:
            client = OpenAI(timeout=45.0, max_retries=0)
            return self.backend.import_syllabus(
                self.profile_id, source, client, model=model, timezone=self.timezone
            )
        except OpenAIError as exc:
            raise PlannerIntegrationError(provider_error_message(exc)) from None
        except (ValueError, OSError) as exc:
            raise PlannerIntegrationError(str(exc)) from None
        except Exception:
            raise PlannerIntegrationError(
                "Syllabus import failed safely. Check that the file is a readable supported document."
            ) from None

    def add_assignment_and_replan(
        self,
        *,
        title: str,
        due_at: str,
        effort_minutes: int | None,
        due_time_assumed: bool = False,
    ) -> dict:
        """Save a deadline task from chat, then schedule it through the verifier."""
        if not isinstance(title, str):
            raise PlannerIntegrationError("Provide an assignment title.")
        title = SafeCalendarChat._normalise_message(title)
        if title is None or len(title) > 180 or detect_injection(title):
            raise PlannerIntegrationError(
                "The assignment title is empty or contains personal, secret, or unsafe text."
            )
        try:
            deadline = datetime.strptime(due_at, "%Y-%m-%d %H:%M")
        except (TypeError, ValueError):
            raise PlannerIntegrationError(
                "Provide the assignment deadline as a date and local time."
            ) from None
        deadline = deadline.replace(tzinfo=self.timezone)
        now = datetime.now(self.timezone)
        if deadline <= now:
            raise PlannerIntegrationError("The assignment deadline must be in the future.")

        if effort_minutes is None:
            estimate = 90
            estimate_source = "policy"
        else:
            estimate = self._whole_number(effort_minutes, "Effort estimate")
            if estimate > 10_000:
                raise PlannerIntegrationError("Effort estimate must be 10,000 minutes or less.")
            estimate_source = "user"

        saved = self.planner_store.load_inputs(self.profile_id)
        task = next(
            (
                item for item in saved.tasks
                if item.title.casefold() == title.casefold()
                and (
                    item.due_at.replace(tzinfo=self.timezone)
                    if item.due_at.tzinfo is None else item.due_at
                ) == deadline
            ),
            None,
        )
        added = task is None
        if task is None:
            task_id = str(uuid4())
            calibration_key = f"chat:{uuid5(NAMESPACE_URL, title.casefold())}"
            task = PlanningTask(
                task_id=task_id,
                title=title,
                effort_minutes=estimate,
                due_at=deadline,
                due_time_assumed=due_time_assumed,
                effort_estimate_source=estimate_source,
                calibration_key=calibration_key,
            )
            self.planner_store.save_inputs(
                self.profile_id,
                profile=saved.profile,
                tasks=[*saved.tasks, task],
                availability=saved.availability,
                commitments=saved.commitments,
                source_evidence=saved.source_evidence,
            )

        action_text = "Added" if added else "That assignment is already in the planner"
        estimate_note = (
            "using a 90-minute starting estimate"
            if added and estimate_source == "policy"
            else f"with a {task.effort_minutes}-minute estimate"
        )
        due_time_note = (
            f" (deadline time assumed: {deadline:%I:%M %p})" if due_time_assumed else ""
        )
        schedule = self._replan_saved_tasks(through=deadline.date())
        due_label = deadline.strftime("%a %b %d at %I:%M %p")
        if schedule["saved"]:
            block_count = sum(
                block.task_id == task.task_id
                for block in schedule["plan"].blocks
            )
            return {
                "saved": True,
                "message": (
                    f"{action_text} {escape(title)}, due {due_label}{due_time_note}, "
                    f"{estimate_note}. The solver scheduled it in {block_count} study "
                    "block(s), verified the plan, and updated the calendar."
                    f"{schedule['effort_adjustment_note']}"
                ),
            }
        if schedule.get("triage"):
            return {
                "saved": False,
                "triage": True,
                "options": schedule.get("options", []),
                "request": schedule.get("request"),
                "summary": schedule.get("summary", ""),
                "message": (
                    f"{action_text} {escape(title)}, due {due_label}{due_time_note}, {estimate_note}. "
                    "Not all scheduled tasks fit the current profile, so the calendar was "
                    "left unchanged. Verified alternatives are ready to review."
                ),
            }
        return {
            "saved": False,
            "message": (
                f"{action_text} {escape(title)}, due {due_label}{due_time_note}, {estimate_note}. "
                f"{schedule['message']}"
            ),
        }

    def add_assignments_and_replan(
        self,
        *,
        assignments: list[dict],
        commitments: list[dict],
    ) -> dict:
        """Persist a validated batch and its fixed-time constraints, then replan once."""
        if not isinstance(assignments, list) or not assignments or len(assignments) > 20:
            raise PlannerIntegrationError("Add between 1 and 20 assignments at a time.")
        if not isinstance(commitments, list) or len(commitments) > 30:
            raise PlannerIntegrationError("Use no more than 30 fixed commitments at a time.")

        saved = self.planner_store.load_inputs(self.profile_id)
        now = datetime.now(self.timezone)
        tasks = list(saved.tasks)
        task_keys = {
            (
                task.title.casefold(),
                task.due_at.astimezone(self.timezone).strftime("%Y-%m-%d %H:%M")
                if task.due_at.tzinfo else task.due_at.strftime("%Y-%m-%d %H:%M"),
            )
            for task in tasks
        }
        added_ids: set[str] = set()
        for item in assignments:
            if not isinstance(item, dict):
                raise PlannerIntegrationError("Each assignment needs structured details.")
            title = item.get("title")
            title = SafeCalendarChat._normalise_message(title)
            if title is None or len(title) > 180 or detect_injection(title):
                raise PlannerIntegrationError(
                    "An assignment title is empty or contains personal, secret, or unsafe text."
                )
            try:
                deadline = datetime.strptime(item.get("due_at"), "%Y-%m-%d %H:%M")
            except (TypeError, ValueError):
                raise PlannerIntegrationError(
                    f"Enter a local date and time deadline for {title}."
                ) from None
            deadline = deadline.replace(tzinfo=self.timezone)
            if deadline <= now:
                raise PlannerIntegrationError(f"The deadline for {title} must be in the future.")
            effort = self._whole_number(item.get("effort_minutes"), f"Effort for {title}")
            if effort > 10_000:
                raise PlannerIntegrationError("Effort estimates must be 10,000 minutes or less.")
            weight = item.get("grade_weight")
            if weight is not None:
                if isinstance(weight, bool):
                    raise PlannerIntegrationError(f"Grade weight for {title} must be from 0 to 100%.")
                try:
                    weight = float(weight)
                except (TypeError, ValueError, OverflowError):
                    raise PlannerIntegrationError(
                        f"Grade weight for {title} must be from 0 to 100%."
                    ) from None
                if not 0 <= weight <= 100:
                    raise PlannerIntegrationError(f"Grade weight for {title} must be from 0 to 100%.")
            key = (title.casefold(), deadline.strftime("%Y-%m-%d %H:%M"))
            if key in task_keys:
                continue
            task_keys.add(key)
            task = PlanningTask(
                task_id=str(uuid4()),
                title=title,
                effort_minutes=effort,
                due_at=deadline,
                grade_weight=weight,
                due_time_assumed=bool(item.get("due_time_assumed", False)),
                effort_estimate_source="user",
                calibration_key=f"chat:{uuid5(NAMESPACE_URL, title.casefold())}",
            )
            tasks.append(task)
            added_ids.add(task.task_id)

        fixed = list(saved.commitments)
        fixed_keys = {
            (item.label.casefold(), item.start.isoformat(), item.end.isoformat())
            for item in fixed
        }
        for item in commitments:
            if not isinstance(item, dict):
                raise PlannerIntegrationError("Each fixed commitment needs structured details.")
            label = item.get("label")
            label = SafeCalendarChat._normalise_message(label)
            if label is None or len(label) > 180 or detect_injection(label):
                raise PlannerIntegrationError(
                    "A commitment label is empty or contains personal, secret, or unsafe text."
                )
            try:
                start = datetime.strptime(item.get("start"), "%Y-%m-%d %H:%M").replace(
                    tzinfo=self.timezone
                )
                end = datetime.strptime(item.get("end"), "%Y-%m-%d %H:%M").replace(
                    tzinfo=self.timezone
                )
                commitment = FixedCommitment(label=label, start=start, end=end)
            except (TypeError, ValueError):
                raise PlannerIntegrationError(
                    f"Enter valid start and end times for {label}."
                ) from None
            key = (label.casefold(), start.isoformat(), end.isoformat())
            if key not in fixed_keys:
                fixed.append(commitment)
                fixed_keys.add(key)

        self.planner_store.save_inputs(
            self.profile_id,
            profile=saved.profile,
            tasks=tasks,
            availability=saved.availability,
            commitments=fixed,
            source_evidence=saved.source_evidence,
        )
        latest_due = max(
            (
                task.due_at.astimezone(self.timezone).date()
                if task.due_at.tzinfo else task.due_at.date()
                for task in tasks
            ),
            default=now.date(),
        )
        schedule = self._replan_saved_tasks(through=latest_due)
        added_count = len(added_ids)
        already_count = len(assignments) - added_count
        action_note = f"Added {added_count} assignment{'s' if added_count != 1 else ''}"
        if already_count:
            action_note += f"; {already_count} were already saved"
        if schedule["saved"]:
            blocks = [block for block in schedule["plan"].blocks if block.task_id in added_ids]
            return {
                "saved": True,
                "message": (
                    f"{action_note}. Replanned with the fixed commitments and saved a verified "
                    f"schedule containing {len(blocks)} study blocks for these new assignments. "
                    "Saved sleep and availability settings were respected."
                    f"{schedule['effort_adjustment_note']}"
                ),
            }
        if schedule.get("triage"):
            return {
                "saved": False,
                "triage": True,
                "options": schedule.get("options", []),
                "request": schedule.get("request"),
                "summary": schedule.get("summary", ""),
                "message": (
                    f"{action_note}. Not all scheduled tasks fit the current profile, "
                    "so the calendar was left unchanged. Verified alternatives are ready to review."
                ),
            }
        return {
            "saved": False,
            "message": f"{action_note}. {schedule['message']}",
        }

    def replan_saved_schedule(self) -> dict:
        """Explicitly regenerate a plan from persisted tasks and user availability."""
        saved = self.planner_store.load_inputs(self.profile_id)
        if not saved.tasks and not self._load_class_study_plan():
            return {
                "saved": False,
                "message": "Add an assignment or save weekly class study targets before replanning.",
            }
        latest_due = max(
            (
                task.due_at.astimezone(self.timezone).date()
                if task.due_at.tzinfo is not None else task.due_at.date()
                for task in saved.tasks
            ),
            default=None,
        )
        result = self._replan_saved_tasks(through=latest_due)
        if result["saved"]:
            return {
                "saved": True,
                "message": (
                    f"Replanned and saved a verified schedule with "
                    f"{len(result['plan'].blocks)} study blocks."
                    f"{result['effort_adjustment_note']}"
                ),
            }
        if result.get("triage"):
            return {
                "saved": False,
                "message": result["message"],
                "triage": True,
                "options": result.get("options", []),
                "request": result.get("request"),
                "summary": result.get("summary", ""),
            }
        return {"saved": False, "message": result["message"]}

    def _replan_saved_tasks(
        self,
        *,
        through: date | None,
    ) -> dict:
        """Replan from saved weekly availability; never infer free time without it."""
        saved = self.planner_store.load_inputs(self.profile_id)
        if not saved.availability:
            return {
                "saved": False,
                "message": "Save your availability in the Planner panel before generating study blocks.",
            }

        # A new solve supersedes any previously applied deferral selection.
        self._save_deferred_task_ids(set())

        today = datetime.now(self.timezone).date()
        max_end = today + timedelta(days=59)
        if through is not None and through > max_end:
            return {
                "saved": False,
                "message": "The deadline is beyond the 60-day planning window; move the Planner window closer to it.",
            }

        defaults = list(self.preference_defaults(today))
        last_day = max(date.fromisoformat(defaults[1]), through or today)
        last_day = min(last_day, max_end)
        defaults[1] = last_day.isoformat()
        try:
            self.save_preferences(*defaults)
            request = self._include_class_study_tasks(
                self.backend.schedule_request(
                    self.profile_id,
                    datetime.combine(today, time.min, self.timezone),
                    datetime.combine(last_day + timedelta(days=1), time.min, self.timezone),
                    slot_minutes=15,
                    minimum_block_gap_minutes=15,
                    adapt_effort_to_fit=True,
                )
            )
            request = self._include_calendar_commitments(request)
            result = self.backend.replan(request)
        except (
            BoardStorageError, PlannerIntegrationError, PlannerStorageError,
            ReplanningError, TimeoutError, ValueError,
        ) as exc:
            return {"saved": False, "message": f"The schedule was not changed: {exc}"}
        if result.saved and result.outcome.plan is not None:
            effort_note = self._effort_adjustment_note(
                len(result.outcome.adjusted_effort_minutes)
            ) + self._record_unscheduled(result.outcome, request)
            return {
                "saved": True,
                "plan": result.outcome.plan,
                "effort_adjustment_note": effort_note,
                "message": (
                    "The solver verified the plan and updated the calendar."
                    f"{effort_note}"
                ),
            }
        if result.outcome.triage_options:
            limit_note = (
                " These are the verified options found in the bounded search."
                if result.outcome.triage_search_incomplete
                else ""
            )
            intro = (
                "Select an option to inspect its proposed schedule. Deferred assignments "
                "stay saved for a later plan; grade weights are shown per assignment."
            )
            option_rows = [
                {
                    "label": self._option_label(option, request),
                    "option": option.model_dump(mode="json"),
                    "description": self._option_description(option, request),
                }
                for option in result.outcome.triage_options
            ]
            return {
                "saved": False,
                "triage": True,
                "options": option_rows,
                "request": request.model_dump(mode="json"),
                "summary": "\n\n".join(
                    [intro, option_rows[0]["description"]]
                    if option_rows else [intro]
                ),
                "message": (
                    "There isn't enough available study time for every assignment, so the "
                    "current calendar was left unchanged. Review the options on Calendar and "
                    "apply one. Deferred items stay saved for a later plan."
                    + limit_note
                ),
            }
        return {
            "saved": False,
            "message": (
                "The solver reached its search limit before finding a verified schedule or "
                "alternative. The calendar was left unchanged. Adjust availability, deadlines, "
                "or effort estimates, then try replanning."
                if result.outcome.triage_search_incomplete
                else "The solver could not find a verified plan. Review availability and deadlines."
            ),
        }

    def _include_calendar_commitments(self, request: ScheduleRequest) -> ScheduleRequest:
        """Treat fixed commitments displayed on Calendar as solver constraints."""
        board_store = self.backend.board_store
        if board_store is None:
            return request

        def local_time(value: datetime) -> datetime:
            return (
                value.replace(tzinfo=self.timezone)
                if value.tzinfo is None
                else value.astimezone(self.timezone)
            )

        commitments = list(request.commitments)
        keys = {
            (
                item.label.strip().casefold(),
                local_time(item.start),
                local_time(item.end),
            )
            for item in commitments
        }
        for event in board_store.load_events():
            if event.get("type") != "Commitment":
                continue
            try:
                label = str(event.get("title", "")).strip()
                start = local_time(datetime.fromisoformat(event["start"]))
                end = local_time(datetime.fromisoformat(event["end"]))
                commitment = FixedCommitment(label=label, start=start, end=end)
            except (KeyError, TypeError, ValueError):
                continue
            key = (label.casefold(), start, end)
            if key not in keys:
                commitments.append(commitment)
                keys.add(key)
        if len(commitments) == len(request.commitments):
            return request
        return request.model_copy(update={"commitments": commitments})

    def _make_request(
        self,
        start_date: str,
        end_date: str,
        weekdays: list[str] | None,
        available_from: str,
        available_until: str,
        daily_limit: Any,
        minimum_session: Any,
        maximum_session: Any,
        preferred_hour: Any,
        sleep_start_hour: Any,
        sleep_end_hour: Any,
    ) -> ScheduleRequest:
        first, last, _, _ = self._preference_values(
            start_date, end_date, weekdays, available_from, available_until,
            daily_limit, minimum_session, maximum_session, preferred_hour,
            sleep_start_hour, sleep_end_hour,
        )
        self.save_preferences(
            start_date, end_date, weekdays, available_from, available_until,
            daily_limit, minimum_session, maximum_session, preferred_hour,
            sleep_start_hour, sleep_end_hour,
        )
        saved = self.planner_store.load_inputs(self.profile_id)
        if not saved.tasks and not self._load_class_study_plan():
            raise PlannerIntegrationError(
                "Import an assignment or save weekly class study targets first."
            )
        return self._include_calendar_commitments(
            self._include_class_study_tasks(
                self.backend.schedule_request(
                    self.profile_id,
                    datetime.combine(first, time.min, self.timezone),
                    datetime.combine(last + timedelta(days=1), time.min, self.timezone),
                    slot_minutes=15,
                    minimum_block_gap_minutes=15,
                    adapt_effort_to_fit=True,
                )
            )
        )

    @staticmethod
    def _option_label(option: TriageOption, request: ScheduleRequest) -> str:
        tasks = {task.task_id: task.title for task in request.tasks}
        deferred = [
            tasks.get(task_id, "Unknown task")
            for task_id in option.deferred_task_ids
        ]
        if not deferred:
            return f"Option {option.rank} - Schedule all items"

        def shorten(title: str) -> str:
            return title if len(title) <= 28 else title[:25].rstrip() + "…"

        preview = ", ".join(shorten(title) for title in deferred[:2])
        if len(deferred) > 2:
            preview += f", +{len(deferred) - 2} more"
        return f"Option {option.rank} - Defer {len(deferred)}: {preview}"

    def _option_description(
        self, option: TriageOption, request: ScheduleRequest
    ) -> str:
        tasks_by_id = {task.task_id: task for task in request.tasks}
        deferred = [
            tasks_by_id[task_id]
            for task_id in option.deferred_task_ids
            if task_id in tasks_by_id
        ]
        lines = [
            f"### Option {option.rank}",
            f"**Assignments scheduled:** {len(option.selected_task_ids)}",
            f"**Assignments deferred:** {len(deferred)}",
        ]
        if deferred:
            lines.append("**Deferred assignments:**")
            for task in deferred:
                item = f"- {escape(task.title)}"
                if task.grade_weight is not None:
                    if task.course_name:
                        item += (
                            f" - {task.grade_weight:g}% of "
                            f"{escape(task.course_name)}'s course grade"
                        )
                    else:
                        item += f" - reported course weight {task.grade_weight:g}%"
                lines.append(item)
        lines.append("**Proposed study blocks:**")
        for block in sorted(option.plan.blocks, key=lambda item: item.start):
            local_start = block.start.astimezone(self.timezone)
            local_end = block.end.astimezone(self.timezone)
            task = tasks_by_id.get(block.task_id)
            title = task.title if task else block.title
            lines.append(
                f"- {local_start.strftime('%a %b %d, %I:%M %p')}–"
                f"{local_end.strftime('%I:%M %p')}: {escape(title)}"
            )
        if not option.plan.blocks:
            lines.append("- No study blocks fit this option.")
        return "\n".join(lines)

    def _record_unscheduled(self, outcome, request: ScheduleRequest) -> str:
        """Mark tasks with no time before their deadline and describe them."""
        ids = list(outcome.unscheduled_task_ids)
        self._save_deferred_task_ids(set(ids))
        if not ids:
            return ""
        tasks = {task.task_id: task for task in request.tasks}
        names = [tasks[task_id].title if task_id in tasks else "Unknown task" for task_id in ids]
        shown = ", ".join(names[:4]) + (f", +{len(names) - 4} more" if len(names) > 4 else "")
        # Say *why*: usually the deadline comes before the next study window.
        next_window = min(
            (window.start for window in request.availability
             if window.end > request.planning_start),
            default=None,
        )
        deadlines = [tasks[task_id].due_at for task_id in ids if task_id in tasks]
        reason = ""
        if next_window is not None and deadlines and max(deadlines) <= next_window:
            local = next_window.astimezone(self.timezone) if next_window.tzinfo else next_window
            reason = (
                f" Your next available study time is {local:%a %b %d, %I:%M %p}, after "
                "their deadline. To work on them today, extend **Study until** in "
                "Settings (for example to 23:00) and press **Save and replan**."
            )
        return (
            f" {len(ids)} task(s) had no available study time before their deadline "
            f"and were left off the calendar: {shown}.{reason or ' Update the due date or availability, or remove them in Assignments.'}"
        )

    @staticmethod
    def _effort_adjustment_note(adjusted_count: int) -> str:
        if not adjusted_count:
            return ""
        return (
            f" Planned study time was reduced for {adjusted_count} task(s) "
            "to fit the available schedule. Saved estimates remain unchanged."
        )

    def replan(
        self,
        start_date: str,
        end_date: str,
        weekdays: list[str] | None,
        available_from: str,
        available_until: str,
        daily_limit: Any,
        minimum_session: Any,
        maximum_session: Any,
        preferred_hour: Any,
        sleep_start_hour: Any,
        sleep_end_hour: Any,
    ) -> dict:
        request = self._make_request(
            start_date, end_date, weekdays, available_from, available_until,
            daily_limit, minimum_session, maximum_session, preferred_hour,
            sleep_start_hour, sleep_end_hour,
        )
        result = self.backend.replan(request)
        options = result.outcome.triage_options
        if result.saved:
            verification = result.verification
            if verification is None or not verification.is_valid or result.outcome.plan is None:
                raise PlannerIntegrationError(
                    "Schedule verification failed. The board was not changed."
                )
            return {
                "saved": True,
                "message": (
                    f"Saved a verified schedule with {len(result.outcome.plan.blocks)} study blocks "
                    f"to the local calendar."
                    f"{self._effort_adjustment_note(len(result.outcome.adjusted_effort_minutes))}"
                    f"{self._record_unscheduled(result.outcome, request)}"
                ),
                "options": [],
                "request": None,
                "summary": "",
            }
        if options:
            limit_note = (
                " These are the verified options found in the bounded search."
                if result.outcome.triage_search_incomplete
                else ""
            )
            option_rows = [
                {
                    "label": self._option_label(option, request),
                    "option": option.model_dump(mode="json"),
                    "description": self._option_description(option, request),
                }
                for option in options
            ]
            intro = (
                "Select an option to inspect its proposed schedule. Deferred assignments "
                "stay saved for a later plan; grade weights are shown per assignment."
            )
            return {
                "saved": False,
                "message": (
                    f"Not all tasks fit this profile and date range. The board was not changed. "
                    f"The solver found {len(option_rows)} ranked alternatives.{limit_note}"
                ),
                "options": option_rows,
                "request": request.model_dump(mode="json"),
                "summary": "\n\n".join(
                    [intro, option_rows[0]["description"]]
                    if option_rows else [intro]
                ),
            }
        return {
            "saved": False,
            "message": (
                "The solver reached its search limit before finding a verified schedule or "
                "alternative. The board was not changed. Adjust availability, deadlines, or "
                "effort estimates, then try replanning."
                if result.outcome.triage_search_incomplete
                else "The solver could not produce a verified schedule or a feasible triage option. "
                "The board was not changed. Review deadlines, estimates, and availability."
            ),
            "options": [],
            "request": None,
            "summary": "",
        }

    def apply_option(
        self,
        option_data: dict,
        original_request_data: dict,
        start_date: str,
        end_date: str,
        weekdays: list[str] | None,
        available_from: str,
        available_until: str,
        daily_limit: Any,
        minimum_session: Any,
        maximum_session: Any,
        preferred_hour: Any,
        sleep_start_hour: Any,
        sleep_end_hour: Any,
    ) -> str:
        current = self._make_request(
            start_date, end_date, weekdays, available_from, available_until,
            daily_limit, minimum_session, maximum_session, preferred_hour,
            sleep_start_hour, sleep_end_hour,
        )
        original = ScheduleRequest.model_validate(original_request_data)
        if current.model_dump(mode="json") != original.model_dump(mode="json"):
            raise PlannerIntegrationError(
                "Planning inputs changed after these options were generated. Generate a new schedule."
            )
        option = TriageOption.model_validate(option_data)
        result = apply_triage_option(self.backend.board_store, current, option)
        if not result.saved or result.verification is None or not result.verification.is_valid:
            raise ReplanningError("The selected option was not saved because verification failed.")
        self._save_deferred_task_ids(set(option.deferred_task_ids))
        return (
            f"Applied verified option {option.rank} with "
            f"{len(option.selected_task_ids)} scheduled tasks. The local board is updated."
            f"{self._effort_adjustment_note(len(result.outcome.adjusted_effort_minutes))}"
        )

    def apply_saved_option(
        self, option_data: dict, original_request_data: dict
    ) -> str:
        """Apply a chat-generated option against current saved planner inputs."""
        try:
            original = ScheduleRequest.model_validate(original_request_data)
            current = self._include_class_study_tasks(
                self.backend.schedule_request(
                    self.profile_id,
                    original.planning_start,
                    original.planning_end,
                    slot_minutes=original.slot_minutes,
                    minimum_block_gap_minutes=original.minimum_block_gap_minutes,
                    adapt_effort_to_fit=original.adapt_effort_to_fit,
                )
            )
            current = self._include_calendar_commitments(current)
        except (PlannerStorageError, TypeError, ValueError) as exc:
            raise PlannerIntegrationError(
                f"Could not validate the saved alternative: {exc}"
            ) from None
        if current.model_dump(mode="json") != original.model_dump(mode="json"):
            raise PlannerIntegrationError(
                "Assignments or profile settings changed after these options were generated. Replan before applying one."
            )
        try:
            option = TriageOption.model_validate(option_data)
        except ValueError as exc:
            raise PlannerIntegrationError("Choose one of the listed alternatives.") from exc
        result = apply_triage_option(self.backend.board_store, current, option)
        if not result.saved or result.verification is None or not result.verification.is_valid:
            raise ReplanningError(
                "The selected option was not saved because verification failed."
            )
        self._save_deferred_task_ids(set(option.deferred_task_ids))
        return (
            f"Applied verified option {option.rank} with "
            f"{len(option.selected_task_ids)} scheduled tasks. The local board is updated."
            f"{self._effort_adjustment_note(len(result.outcome.adjusted_effort_minutes))}"
        )
