from datetime import date

from juggle.date_resolver import resolve_due_date


def test_resolves_explicit_and_anchored_relative_dates():
    explicit = resolve_due_date("October 15, 2027")
    relative = resolve_due_date("two weeks after October 15, 2027")

    assert explicit.value == date(2027, 10, 15)
    assert relative.value == date(2027, 10, 29)


def test_resolves_course_weekday_from_week_one_monday():
    result = resolve_due_date(
        "Thursday of week 7 (October 11–17)",
        term_week_one_monday="2027-08-30",
    )

    assert result.value == date(2027, 10, 14)


def test_refuses_ranges_and_missing_calendar_context():
    date_range = resolve_due_date("September 2–3, 2027")
    week_without_anchor = resolve_due_date("Thursday of week 7")

    assert not date_range.resolved
    assert "range" in date_range.reason
    assert not week_without_anchor.resolved
