"""Sample events and calendar operations for the UI prototype."""

import calendar
from datetime import date, datetime, time, timedelta
from math import isfinite
from uuid import uuid4


def sample_events(today: date) -> list[dict]:
    monday = today - timedelta(days=today.weekday())
    return [
        {
            "id": "sample-essay",
            "title": "Work on essay",
            "start": datetime.combine(today, time(9)).isoformat(timespec="minutes"),
            "end": datetime.combine(today, time(10)).isoformat(timespec="minutes"),
            "type": "Study",
            "completed": False,
            "actual_minutes": None,
        },
        {
            "id": "sample-class",
            "title": "Class",
            "start": datetime.combine(today, time(13)).isoformat(timespec="minutes"),
            "end": datetime.combine(today, time(14)).isoformat(timespec="minutes"),
            "type": "Commitment",
            "completed": False,
            "actual_minutes": None,
        },
        {
            "id": "sample-reading",
            "title": "Read chapter",
            "start": datetime.combine(
                monday + timedelta(days=4), time(10)
            ).isoformat(timespec="minutes"),
            "end": datetime.combine(
                monday + timedelta(days=4), time(11)
            ).isoformat(timespec="minutes"),
            "type": "Study",
            "completed": False,
            "actual_minutes": None,
        },
    ]


def calendar_weeks(selected: date, view: str) -> list[list[date]]:
    if view == "Day":
        return [[selected]]
    if view == "Week":
        monday = selected - timedelta(days=selected.weekday())
        return [[monday + timedelta(days=offset) for offset in range(7)]]
    if view == "Month":
        return calendar.Calendar(firstweekday=0).monthdatescalendar(
            selected.year, selected.month
        )
    raise ValueError(f"Unknown calendar view: {view}")


def move_date(selected: date, view: str, direction: int) -> date:
    if view == "Day":
        return selected + timedelta(days=direction)
    if view == "Week":
        return selected + timedelta(weeks=direction)
    if view == "Month":
        month_index = selected.year * 12 + selected.month - 1 + direction
        year, month = divmod(month_index, 12)
        month += 1
        return date(year, month, min(selected.day, calendar.monthrange(year, month)[1]))
    raise ValueError(f"Unknown calendar view: {view}")


def events_on_day(events: list[dict], day: date) -> list[dict]:
    start = datetime.combine(day, time.min)
    end = start + timedelta(days=1)
    return sorted(
        (
            event for event in events
            if datetime.fromisoformat(event["start"]) < end
            and datetime.fromisoformat(event["end"]) > start
        ),
        key=lambda event: (event["start"], event["title"].casefold()),
    )


def save_event(
    events: list[dict],
    event_id: str | None,
    title: str,
    start_text: str,
    end_text: str,
    event_type: str,
) -> tuple[list[dict], str]:
    title = title.strip()
    if not title:
        raise ValueError("Enter an event title.")
    try:
        start = datetime.strptime(start_text.strip(), "%Y-%m-%d %H:%M")
        end = datetime.strptime(end_text.strip(), "%Y-%m-%d %H:%M")
    except ValueError as exc:
        raise ValueError("Use dates and times in YYYY-MM-DD HH:MM format.") from exc
    if end <= start:
        raise ValueError("The end must be after the start.")
    if event_type not in ("Study", "Commitment"):
        raise ValueError("Choose an event type.")

    existing = next((event for event in events if event["id"] == event_id), None)
    if event_id is not None and existing is None:
        raise ValueError("That event no longer exists.")
    saved_id = event_id or str(uuid4())
    event = {
        "id": saved_id,
        "task_id": existing.get("task_id") if existing and event_type == "Study" else None,
        "calibration_key": existing.get("calibration_key") if existing and event_type == "Study" else None,
        "title": title,
        "start": start.isoformat(timespec="minutes"),
        "end": end.isoformat(timespec="minutes"),
        "type": event_type,
        "completed": existing["completed"] if existing and event_type == "Study" else False,
        "actual_minutes": existing["actual_minutes"] if existing and event_type == "Study" else None,
    }
    return [item for item in events if item["id"] != saved_id] + [event], saved_id


def complete_event(events: list[dict], event_id: str, minutes: float | None) -> list[dict]:
    event = next((item for item in events if item["id"] == event_id), None)
    if event is None:
        raise ValueError("Select an existing event first.")
    if event["type"] != "Study":
        raise ValueError("Only study events can be marked complete.")
    if minutes is not None and (
        not isfinite(minutes) or minutes <= 0 or int(minutes) != minutes
    ):
        raise ValueError("Enter a positive whole number of minutes.")
    return [
        {
            **item,
            "completed": True,
            "actual_minutes": int(minutes) if minutes is not None else None,
        }
        if item["id"] == event_id else item
        for item in events
    ]
