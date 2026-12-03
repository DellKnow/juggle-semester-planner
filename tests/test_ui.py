from datetime import date
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from juggle.canvas_client import CanvasClientError
from juggle.canvas_import import CanvasTodoTask
from ui.app import create_app
from ui.board_storage import BoardStore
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


class PersistentBoardUITests(unittest.TestCase):
    def setUp(self):
        self.temp = TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.store = BoardStore(Path(self.temp.name) / "board.sqlite3")
        self.store.load_or_initialize([])
        with patch("ui.app.BoardStore", return_value=self.store):
            app = create_app()
        self.callbacks = {
            entry.fn.__name__: entry.fn
            for entry in app.fns.values() if entry.fn is not None
        }

    def add_event(self, events, title):
        result = self.callbacks["save_details"](
            events, None, title, "2026-12-01 09:00", "2026-12-01 10:00", "Study"
        )
        return result[0], result[1]

    def test_completion_with_and_without_duration_survives_reload(self):
        events, first = self.add_event([], "First")
        events, second = self.add_event(events, "Second")
        events, message, _ = self.callbacks["mark_complete"](events, first, None)
        self.assertEqual(message, "Completed.")
        events, message, _ = self.callbacks["mark_complete"](events, second, 45)
        self.assertEqual(message, "Completed in 45 minutes.")
        reloaded = BoardStore(self.store.path).load_or_initialize([])
        self.assertEqual(reloaded, events)
        self.assertEqual(
            [(event["completed"], event["actual_minutes"]) for event in reloaded],
            [(True, None), (True, 45)] if reloaded[0]["id"] == first
            else [(True, 45), (True, None)],
        )

    def test_sessions_preserve_distinct_changes_and_reject_stale_edits(self):
        session_a, first = self.add_event([], "First")
        session_b = list(session_a)
        session_a, second = self.add_event(session_a, "Second")
        session_b, _, _ = self.callbacks["mark_complete"](session_b, first, None)
        self.assertEqual({event["id"] for event in session_b}, {first, second})

        rejected = self.callbacks["save_details"](
            session_a, first, "Stale edit", "2026-12-01 09:00",
            "2026-12-01 10:00", "Study",
        )
        self.assertIn("Refresh the schedule", rejected[-1])
        self.assertEqual(self.store.load_events(), session_b)
        refreshed, selected, _, _ = self.callbacks["refresh_schedule"](session_a)
        self.assertEqual(refreshed, session_b)
        self.assertIsNone(selected)
        edited = self.callbacks["save_details"](
            refreshed, first, "Edited", "2026-12-01 09:00",
            "2026-12-01 10:00", "Study",
        )[0]
        self.assertEqual(next(event for event in edited if event["id"] == first)["title"], "Edited")
        deleted = self.callbacks["delete_event"](edited, second)[0]
        self.assertEqual([event["id"] for event in deleted], [first])
        self.assertEqual(self.store.load_events(), deleted)

    def test_empty_board_remains_empty_after_deletion(self):
        events, event_id = self.add_event([], "Only event")
        self.callbacks["delete_event"](events, event_id)
        self.assertEqual(BoardStore(self.store.path).load_or_initialize(events), [])

    def test_completion_records_task_effort_only_after_all_blocks_finish(self):
        events = [
            {
                "id": f"block-{index}", "task_id": "task", "calibration_key": "course",
                "title": "Essay", "start": f"2026-12-0{index}T09:00",
                "end": f"2026-12-0{index}T10:00", "type": "Study",
                "completed": False, "actual_minutes": None,
            }
            for index in (1, 2)
        ]
        self.store.save_events(events)
        events, _, status = self.callbacks["mark_complete"](events, "block-1", 40)
        self.assertIn("saved", status)
        self.assertEqual(self.store.effort_history("course"), [])
        events, _, status = self.callbacks["mark_complete"](events, "block-2", 55)
        self.assertIn("saved", status)
        self.assertEqual(self.store.effort_history("course"), [95])
        self.assertEqual(self.store.load_events(), events)
        self.assertEqual(events[0]["task_id"], "task")
        self.assertEqual(events[0]["calibration_key"], "course")

    def test_canvas_import_and_error_clear_token_without_changing_board(self):
        task = CanvasTodoTask(
            planning_task_id="task-1", source_course_id="1", source_assignment_id="2", title="Essay",
            due_at=None, kind="assignment",
        )
        with patch("ui.planner_integration.CanvasClient") as client:
            client.return_value.fetch_todo.return_value = [task]
            result = self.callbacks["load_canvas_todo"](
                "https://canvas.example.edu", "secret", self.store.load_events()
            )
            rows, message, token = result[:3]
            self.assertEqual(rows, [["1", "Assignment", "Essay", "No due date", 90]])
            self.assertIn("Read 1 Canvas items", message)
            self.assertIn("enter its due date", message)
            self.assertEqual(token["value"], "")
            self.assertEqual(result[3], [task])
            client.return_value.fetch_todo.side_effect = CanvasClientError("Rejected")
            result = self.callbacks["load_canvas_todo"](
                "https://canvas.example.edu", "secret", self.store.load_events()
            )
            rows, message, token = result[:3]
            self.assertEqual(rows, [])
            self.assertIn("Rejected", message)
            self.assertEqual(token["value"], "")
        self.assertEqual(self.store.load_events(), [])


if __name__ == "__main__":
    unittest.main()
