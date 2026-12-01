from datetime import date
import unittest

from ui.calendar_data import (
    calendar_weeks,
    complete_event,
    events_on_day,
    move_date,
    save_event,
)
from ui.calendar_layout import positioned_events
from ui.calendar_view import date_range_label, render_calendar
from ui.board_api import mark_done, mark_pending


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
        for minutes in (0, -1, 1.5, float("nan"), float("inf")):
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

    def test_completion_without_duration_is_preserved_and_can_be_reopened(self):
        events, event_id = save_event(
            [], None, "Essay", "2026-12-01 09:00", "2026-12-01 10:00", "Study"
        )
        completed = mark_done(events, event_id)
        self.assertTrue(completed[0]["completed"])
        self.assertIsNone(completed[0]["actual_minutes"])
        edited, _ = save_event(
            completed, event_id, "Edited", "2026-12-01 09:00",
            "2026-12-01 10:00", "Study",
        )
        self.assertTrue(edited[0]["completed"])
        self.assertIsNone(edited[0]["actual_minutes"])
        reopened = mark_pending(edited, event_id)
        self.assertFalse(reopened[0]["completed"])
        self.assertIsNone(reopened[0]["actual_minutes"])
        self.assertFalse(events[0]["completed"])


class CalendarRenderingTests(unittest.TestCase):
    def make_event(self, events, title, start, end):
        return save_event(events, None, title, start, end, "Study")[0]

    def test_positions_and_lanes_for_overlapping_and_adjacent_events(self):
        events = []
        for title, start, end in [
            ("A", "2026-12-01 09:30", "2026-12-01 10:45"),
            ("B", "2026-12-01 10:00", "2026-12-01 11:00"),
            ("C", "2026-12-01 10:45", "2026-12-01 11:30"),
            ("D", "2026-12-01 11:30", "2026-12-01 12:00"),
        ]:
            events = self.make_event(events, title, start, end)
        result = {item.event["title"]: item for item in positioned_events(events, date(2026, 12, 1))}
        self.assertEqual((result["A"].start_minute, result["A"].duration_minutes), (570, 75))
        self.assertEqual((result["A"].lane, result["B"].lane, result["C"].lane), (0, 1, 0))
        self.assertEqual([result[name].lane_count for name in "ABCD"], [2, 2, 2, 1])

    def test_overnight_segment_is_clipped_and_midnight_end_is_exclusive(self):
        events = self.make_event([], "Night", "2026-12-01 23:30", "2026-12-03 00:00")
        first = positioned_events(events, date(2026, 12, 1))[0]
        second = positioned_events(events, date(2026, 12, 2))[0]
        self.assertEqual((first.start_minute, first.duration_minutes), (1410, 30))
        self.assertEqual((second.start_minute, second.duration_minutes), (0, 1440))
        self.assertEqual(positioned_events(events, date(2026, 12, 3)), [])

    def test_renderer_escapes_titles_and_uses_actual_dimensions(self):
        events = self.make_event(
            [], '<img src=x onerror="alert(1)">', "2026-12-01 09:30", "2026-12-01 10:45"
        )
        html = render_calendar(events, date(2026, 12, 1), "Day")
        self.assertIn("top:570px;height:75px;", html)
        self.assertIn("&lt;img", html)
        self.assertNotIn("<img", html)
        self.assertIn('aria-label=', html)

    def test_date_range_labels_cover_all_views(self):
        day = date(2026, 12, 1)
        self.assertEqual(date_range_label(day, "Day"), "Tuesday, December 01, 2026")
        self.assertEqual(date_range_label(day, "Week"), "Nov 30, 2026 - Dec 06, 2026")
        self.assertEqual(date_range_label(day, "Month"), "December 2026")


if __name__ == "__main__":
    unittest.main()
