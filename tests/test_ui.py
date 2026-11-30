from datetime import date
import unittest

from ui.calendar_data import (
    calendar_weeks,
    complete_event,
    events_on_day,
    move_date,
    save_event,
)


class CalendarDataTests(unittest.TestCase):
    def test_navigation_and_month_grid_across_year_boundary(self):
        day = date(2026, 12, 31)
        self.assertEqual(move_date(day, "Month", 1), date(2027, 1, 31))
        self.assertEqual(move_date(date(2027, 1, 31), "Month", 1), date(2027, 2, 28))
        self.assertEqual(calendar_weeks(day, "Week")[0][0], date(2026, 12, 28))
        self.assertEqual(calendar_weeks(date(2027, 2, 1), "Month")[-1][-1], date(2027, 2, 28))

    def test_events_show_on_each_overlapping_day_but_not_end_midnight(self):
        events, _ = save_event(
            [], None, "Overnight", "2026-12-01 23:00", "2026-12-03 00:00", "Study"
        )
        self.assertEqual(len(events_on_day(events, date(2026, 12, 1))), 1)
        self.assertEqual(len(events_on_day(events, date(2026, 12, 2))), 1)
        self.assertEqual(events_on_day(events, date(2026, 12, 3)), [])

    def test_save_rejects_invalid_input_without_changing_original(self):
        events = []
        for title, start, end in [
            ("", "2026-12-01 09:00", "2026-12-01 10:00"),
            ("Study", "bad", "2026-12-01 10:00"),
            ("Study", "2026-12-01 10:00", "2026-12-01 09:00"),
            ("Study", "2026-12-01 09:00:30", "2026-12-01 10:00"),
            ("Study", "2026-12-01", "2026-12-01 10:00"),
            ("Study", "2026-12-01T09:00+00:00", "2026-12-01T10:00+00:00"),
        ]:
            with self.subTest(title=title, start=start):
                with self.assertRaises(ValueError):
                    save_event(events, None, title, start, end, "Study")
                self.assertEqual(events, [])

    def test_edit_and_completion_preserve_identity_and_validate_duration(self):
        events, event_id = save_event(
            [], None, "Essay", "2026-12-01 09:00", "2026-12-01 10:00", "Study"
        )
        for minutes in (None, 0, -1, 1.5):
            with self.subTest(minutes=minutes), self.assertRaises(ValueError):
                complete_event(events, event_id, minutes)
        completed = complete_event(events, event_id, 45)
        edited, edited_id = save_event(
            completed, event_id, "Edited", "2026-12-01 09:30",
            "2026-12-01 10:30", "Study",
        )
        self.assertEqual(edited_id, event_id)
        self.assertEqual(edited[0]["actual_minutes"], 45)
        self.assertTrue(edited[0]["completed"])
        self.assertFalse(events[0]["completed"])
        with self.assertRaises(ValueError):
            save_event(events, "missing", "Edited", "2026-12-01 09:30", "2026-12-01 10:30", "Study")

    def test_commitments_cannot_be_marked_complete(self):
        events, event_id = save_event(
            [], None, "Class", "2026-12-01 09:00", "2026-12-01 10:00", "Commitment"
        )
        with self.assertRaises(ValueError):
            complete_event(events, event_id, 30)


if __name__ == "__main__":
    unittest.main()
