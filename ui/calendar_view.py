"""HTML rendering for the standalone prototype calendar."""

from datetime import date, datetime
from html import escape

from .calendar_data import calendar_weeks, events_on_day
from .calendar_layout import positioned_events


def date_range_label(day: date, mode: str) -> str:
    weeks = calendar_weeks(day, mode)
    if mode == "Month":
        return day.strftime("%B %Y")
    if mode == "Week":
        return f"{weeks[0][0]:%b %d, %Y} - {weeks[0][-1]:%b %d, %Y}"
    return day.strftime("%A, %B %d, %Y")


def event_button(event: dict, classes: str, style: str = "") -> str:
    start = datetime.fromisoformat(event["start"])
    end = datetime.fromisoformat(event["end"])
    if start.date() == end.date():
        event_time = f"{start:%H:%M}-{end:%H:%M}"
    else:
        event_time = f"{start:%b %d %H:%M} - {end:%b %d %H:%M}"
    title = event["title"]
    prefix = "Done: " if event["completed"] else ""
    label = f"{prefix}{title}, {start:%b %d, %Y %H:%M} to {end:%b %d, %Y %H:%M}"
    completed = " is-complete" if event["completed"] else ""
    if event["type"] == "Commitment":
        kind = " is-commitment"
    elif str(event.get("task_id") or "").startswith("class-study:"):
        kind = " is-class-study"
    else:
        kind = ""
    check = "✓ " if event["completed"] else ""
    return (
        f'<button type="button" class="{classes}{completed}{kind}" '
        f'data-event-id="{escape(event["id"], quote=True)}" '
        f'aria-label="{escape(label, quote=True)}" title="{escape(label, quote=True)}" '
        f'style="{style}"><span class="event-title">{escape(check + title)}</span>'
        f'<span class="event-time">{escape(event_time)}</span></button>'
    )


def render_calendar(
    events: list[dict],
    day: date,
    mode: str,
    *,
    today: date | None = None,
    now: datetime | None = None,
) -> str:
    weeks = calendar_weeks(day, mode)
    today = today or (now.date() if now else datetime.now().astimezone().date())
    if mode == "Month":
        cells = []
        for week in weeks:
            for cell_day in week:
                adjacent = " is-adjacent" if cell_day.month != day.month else ""
                today_class = " is-today" if cell_day == today else ""
                items = "".join(
                    event_button(event, "month-event")
                    for event in events_on_day(events, cell_day)
                )
                cells.append(
                    f'<div class="month-day{adjacent}{today_class}">'
                    f'<div class="month-date">{cell_day:%a %b %d}</div>{items}</div>'
                )
        return (
            '<div class="calendar-scroll month-scroll" role="region" '
            'aria-label="Month calendar" tabindex="0">'
            f'<div class="month-grid">{"".join(cells)}</div></div>'
        )

    days = weeks[0]
    day_layouts = [(cell_day, positioned_events(events, cell_day)) for cell_day in days]
    widths = [
        max(72, max((item.lane_count for item in layout), default=1) * 48)
        for _, layout in day_layouts
    ]
    columns = " ".join(f"minmax({width}px, 1fr)" for width in widths)
    header = "".join(
        f'<div class="day-heading{" is-today" if cell_day == today else ""}">'
        f'{cell_day:%a %d}</div>'
        for cell_day in days
    )
    hours = "".join(
        f'<div class="hour-label" style="top:{hour * 60}px">{hour:02d}:00</div>'
        for hour in range(24)
    )
    day_columns = []
    event_list = []
    listed_ids = set()
    for cell_day, layout in day_layouts:
        buttons = []
        for item in layout:
            style = (
                f"top:{item.start_minute}px;height:{item.duration_minutes}px;"
                f"left:{100 * item.lane / item.lane_count:.6f}%;"
                f"width:{100 / item.lane_count:.6f}%"
            )
            buttons.append(event_button(item.event, "time-event", style))
            if item.event["id"] not in listed_ids:
                event_list.append(event_button(item.event, "list-event"))
                listed_ids.add(item.event["id"])
        today_class = " is-today" if cell_day == today else ""
        now_line = ""
        if now is not None and cell_day == now.date():
            now_line = (
                f'<div class="now-line" style="top:{now.hour * 60 + now.minute}px" '
                'aria-hidden="true"></div>'
            )
        day_columns.append(
            f'<div class="time-day{today_class}">{now_line}{"".join(buttons)}</div>'
        )

    minimum_width = 56 + sum(widths)
    starts = [item.start_minute for _, layout in day_layouts for item in layout]
    # The client scrolls to the first event (or 08:00) when a range opens.
    first_minute = min(starts) if starts else 8 * 60
    accessible_list = (
        '<details class="event-list"><summary>Event list</summary>'
        + "".join(event_list) + "</details>"
        if event_list else ""
    )
    return (
        '<div class="calendar-scroll timeline-scroll" role="region" '
        f'aria-label="Time calendar" tabindex="0" data-first-minute="{first_minute}" '
        f'data-range="{days[0].isoformat()}:{len(days)}">'
        f'<div class="timeline" style="min-width:{minimum_width}px">'
        '<div class="timeline-header">'
        '<div class="time-heading">Time</div>'
        f'<div class="day-headings" style="grid-template-columns:{columns}">{header}</div></div>'
        '<div class="timeline-body">'
        f'<div class="time-labels">{hours}</div>'
        f'<div class="time-days" style="grid-template-columns:{columns}">{"".join(day_columns)}</div>'
        "</div></div></div>"
        f"{accessible_list}"
    )
