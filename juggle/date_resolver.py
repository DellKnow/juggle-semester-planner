"""Deterministic resolution of common syllabus deadline expressions."""

from __future__ import annotations

import re
from calendar import month_name
from dataclasses import dataclass
from datetime import date, timedelta
from typing import Mapping


@dataclass(frozen=True)
class DateResolution:
    value: date | None
    resolved: bool
    reason: str | None = None


_WEEKDAY = {
    name.casefold(): index
    for index, name in enumerate(
        ("Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday")
    )
}
_MONTH = {name.casefold(): index for index, name in enumerate(month_name) if name}
_MONTH.update({name[:3]: index for name, index in list(_MONTH.items())})
_ORDINALS = {
    "one": 1, "two": 2, "three": 3, "four": 4, "five": 5,
    "six": 6, "seven": 7, "eight": 8, "nine": 9, "ten": 10,
}


def _unresolved(reason: str) -> DateResolution:
    return DateResolution(value=None, resolved=False, reason=reason)


def resolve_due_date(
    expression: str | None,
    *,
    term_week_one_monday: date | str | None = None,
    reference_year: int | None = None,
    relative_anchors: Mapping[str, date | str] | None = None,
) -> DateResolution:
    """Resolve explicit dates, course-week weekdays, and anchored week offsets.

    Ambiguous ranges and expressions requiring missing calendar context remain
    unresolved. This function deliberately does not guess from today's date.
    """
    if not expression or not expression.strip():
        return _unresolved("No due-date expression was supplied.")
    text = re.sub(r"\s+", " ", expression.strip())

    week_start: date | None = None
    if isinstance(term_week_one_monday, str):
        try:
            week_start = date.fromisoformat(term_week_one_monday)
        except ValueError:
            return _unresolved("The course week-one date is invalid.")
    elif isinstance(term_week_one_monday, date):
        week_start = term_week_one_monday
    if week_start is not None and week_start.weekday() != 0:
        return _unresolved("The course week-one anchor must be a Monday.")

    weekday_pattern = r"\b(?:(Monday|Tuesday|Wednesday|Thursday|Friday|Saturday|Sunday)\s+(?:of|in)\s+week\s+(\d+)|(week\s+(\d+)\s+(?:on\s+)?(Monday|Tuesday|Wednesday|Thursday|Friday|Saturday|Sunday)))\b"
    weekday_match = re.search(weekday_pattern, text, flags=re.IGNORECASE)
    if weekday_match:
        if week_start is None:
            return _unresolved("A Monday date for course week 1 is required.")
        if weekday_match.group(1):
            weekday = weekday_match.group(1).casefold()
            week_number = int(weekday_match.group(2))
        else:
            week_number = int(weekday_match.group(4))
            weekday = weekday_match.group(5).casefold()
        if week_number < 1 or week_number > 60:
            return _unresolved("Course week number is outside the supported range.")
        value = week_start + timedelta(days=(week_number - 1) * 7 + _WEEKDAY[weekday])
        return DateResolution(value, True)

    offset_match = re.search(
        r"\b(one|two|three|four|five|six|seven|eight|nine|ten|\d+)\s+weeks?\s+after\s+(?:the\s+)?(.+?)\s*$",
        text,
        flags=re.IGNORECASE,
    )
    if offset_match:
        count_text = offset_match.group(1).casefold()
        count = _ORDINALS.get(count_text, int(count_text) if count_text.isdigit() else 0)
        anchor_text = re.sub(r"[^a-z0-9 ]", "", offset_match.group(2).casefold()).strip()
        anchors = {
            re.sub(r"[^a-z0-9 ]", "", key.casefold()).strip(): value
            for key, value in (relative_anchors or {}).items()
        }
        anchor_value = anchors.get(anchor_text)
        if anchor_value is None:
            literal = resolve_due_date(offset_match.group(2), reference_year=reference_year)
            anchor = literal.value if literal.resolved else None
        else:
            try:
                anchor = date.fromisoformat(anchor_value) if isinstance(anchor_value, str) else anchor_value
            except ValueError:
                anchor = None
        if anchor is None:
            return _unresolved("The relative date anchor is missing or ambiguous.")
        return DateResolution(anchor + timedelta(weeks=count), True)

    iso_dates = re.findall(r"\b(20\d{2}-\d{2}-\d{2})\b", text)
    if iso_dates:
        try:
            values = {date.fromisoformat(value) for value in iso_dates}
        except ValueError:
            return _unresolved("The ISO date is invalid.")
        if len(values) == 1:
            return DateResolution(next(iter(values)), True)
        return _unresolved("The expression contains conflicting dates.")

    month_pattern = r"\b(" + "|".join(sorted(_MONTH, key=len, reverse=True)) + r")\.?\s+(\d{1,2})(?:st|nd|rd|th)?(?:,?\s+(20\d{2}))?\b"
    named_dates: set[date] = set()
    named_matches: list[re.Match[str]] = []
    for match in re.finditer(month_pattern, text, flags=re.IGNORECASE):
        named_matches.append(match)
        if re.match(r"\s*(?:[-–—]|to)\s*\d{1,2}\b", text[match.end():], re.IGNORECASE):
            return _unresolved("The expression contains a date range.")
        month = _MONTH[match.group(1).casefold().rstrip(".")]
        year_text = match.group(3)
        year = int(year_text) if year_text else reference_year
        if year is None:
            return _unresolved("A year is missing and no reference year was supplied.")
        try:
            named_dates.add(date(year, month, int(match.group(2))))
        except ValueError:
            return _unresolved("The named month date is invalid.")
    if named_dates:
        if any(
            re.match(r"\s*(?:[-–—]|to)\s*\d{1,2}\b", text[match.end():], re.IGNORECASE)
            for match in named_matches
        ):
            return _unresolved("The expression contains a date range.")
        if len(named_dates) == 1:
            return DateResolution(next(iter(named_dates)), True)
        return _unresolved("The expression contains conflicting dates.")

    return _unresolved("The expression needs a date format or calendar rule that is not supported.")
