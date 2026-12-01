"""Time-grid geometry for the prototype calendar."""

from dataclasses import dataclass
from datetime import date, datetime, time, timedelta

from .calendar_data import events_on_day


@dataclass(frozen=True)
class PositionedEvent:
    event: dict
    start_minute: int
    duration_minutes: int
    lane: int
    lane_count: int


def positioned_events(events: list[dict], day: date) -> list[PositionedEvent]:
    """Clip events to a day and assign lanes within each overlapping group."""
    day_start = datetime.combine(day, time.min)
    day_end = day_start + timedelta(days=1)
    segments = []
    for event in events_on_day(events, day):
        start = max(datetime.fromisoformat(event["start"]), day_start)
        end = min(datetime.fromisoformat(event["end"]), day_end)
        segments.append((
            event,
            int((start - day_start).total_seconds() // 60),
            int((end - day_start).total_seconds() // 60),
        ))
    segments.sort(key=lambda item: (item[1], item[2], item[0]["id"]))

    positioned: list[PositionedEvent] = []
    group: list[tuple[dict, int, int, int]] = []
    lane_ends: list[int] = []
    group_end = 0

    def finish_group() -> None:
        for event, start, end, lane in group:
            positioned.append(PositionedEvent(event, start, end - start, lane, len(lane_ends)))

    for event, start, end in segments:
        if group and start >= group_end:
            finish_group()
            group = []
            lane_ends = []
        lane = next((index for index, lane_end in enumerate(lane_ends) if lane_end <= start), len(lane_ends))
        if lane == len(lane_ends):
            lane_ends.append(end)
        else:
            lane_ends[lane] = end
        group.append((event, start, end, lane))
        group_end = max(group_end, end) if len(group) > 1 else end

    finish_group()
    return positioned
