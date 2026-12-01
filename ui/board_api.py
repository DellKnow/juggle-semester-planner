"""Stateless board actions for the UI and future AI tool calls.

Each mutation returns a new event list. The caller owns persistence; the UI
saves successful changes through ui/board_storage.py. AI tools can reuse these
operations without importing UI widgets.
"""

from datetime import datetime
from typing import Literal

from .calendar_data import complete_event, save_event

EventKind = Literal["Study", "Commitment"]
BoardEvents = list[dict]


def add(
    events: BoardEvents,
    title: str,
    start: str,
    end: str,
    event_type: EventKind = "Study",
) -> tuple[BoardEvents, str]:
    """Add a study block or fixed commitment; times use YYYY-MM-DD HH:MM."""
    return save_event(events, None, title, start, end, event_type)


def edit(
    events: BoardEvents,
    event_id: str,
    title: str,
    start: str,
    end: str,
    event_type: EventKind,
) -> tuple[BoardEvents, str]:
    """Edit an existing board item while retaining its identity."""
    return save_event(events, event_id, title, start, end, event_type)


def move(
    events: BoardEvents,
    event_id: str,
    start: str,
    end: str,
) -> tuple[BoardEvents, str]:
    """Move or resize an item without changing its title, type, or completion."""
    event = get_event(events, event_id)
    return edit(
        events, event_id, event["title"], start, end, event["type"]
    )


def mark_done(
    events: BoardEvents, event_id: str, actual_minutes: float | None = None
) -> BoardEvents:
    """Complete a study block, optionally recording actual effort in whole minutes."""
    return complete_event(events, event_id, actual_minutes)


def mark_pending(events: BoardEvents, event_id: str) -> BoardEvents:
    """Reopen a completed study block and clear its actual-effort record."""
    event = get_event(events, event_id)
    if event["type"] != "Study":
        raise ValueError("Only study events can be reopened.")
    return [
        {
            **item,
            "completed": False,
            "actual_minutes": None,
        }
        if item["id"] == event_id else item
        for item in events
    ]


def delete(events: BoardEvents, event_id: str) -> BoardEvents:
    """Remove an item from the board."""
    get_event(events, event_id)
    return [item for item in events if item["id"] != event_id]


def get_event(events: BoardEvents, event_id: str) -> dict:
    """Return a copy of one event by its stable board ID."""
    event = next((item for item in events if item["id"] == event_id), None)
    if event is None:
        raise ValueError("That event no longer exists.")
    return dict(event)


def list_events(
    events: BoardEvents,
    start: str | None = None,
    end: str | None = None,
    event_type: EventKind | None = None,
    include_completed: bool = True,
) -> BoardEvents:
    """List events overlapping [start, end), optionally filtered by type/status."""
    start_bound = datetime.fromisoformat(start) if start else None
    end_bound = datetime.fromisoformat(end) if end else None
    if start_bound and end_bound and end_bound <= start_bound:
        raise ValueError("The end filter must be after the start filter.")
    if event_type not in (None, "Study", "Commitment"):
        raise ValueError("Choose Study or Commitment as the event type.")

    selected = []
    for item in events:
        item_start = datetime.fromisoformat(item["start"])
        item_end = datetime.fromisoformat(item["end"])
        if start_bound and item_end <= start_bound:
            continue
        if end_bound and item_start >= end_bound:
            continue
        if event_type and item["type"] != event_type:
            continue
        if not include_completed and item["completed"]:
            continue
        selected.append(dict(item))
    return sorted(selected, key=lambda item: (item["start"], item["id"]))


def find_conflicts(events: BoardEvents, event_id: str) -> BoardEvents:
    """Return other items whose times overlap the selected board item."""
    event = get_event(events, event_id)
    start = datetime.fromisoformat(event["start"])
    end = datetime.fromisoformat(event["end"])
    conflicts = []
    for other in events:
        if other["id"] == event_id:
            continue
        other_start = datetime.fromisoformat(other["start"])
        other_end = datetime.fromisoformat(other["end"])
        if start < other_end and end > other_start:
            conflicts.append(dict(other))
    return sorted(conflicts, key=lambda item: (item["start"], item["id"]))
