from datetime import datetime, timedelta
from zoneinfo import ZoneInfo

from juggle.canvas_import import CanvasTodoTask
from juggle.planner_store import PlannerStore
from ui.board_storage import BoardStore
from ui.planner_integration import PlannerIntegration


def canvas_task(*, due_at=None, title="HW10"):
    return CanvasTodoTask(
        task_id="canvas-1",
        planning_task_id="planner-canvas-1",
        source_course_id="42",
        source_assignment_id="107",
        title=title,
        due_at=due_at,
        kind="assignment",
    )


def make_planner(tmp_path):
    board = BoardStore(tmp_path / "board.sqlite3")
    board.load_or_initialize([])
    planner = PlannerStore(tmp_path / "planner.sqlite3")
    return PlannerIntegration(board, planner), board, planner


def test_canvas_missing_due_date_can_be_corrected_and_imported(tmp_path):
    integration, _, planner_store = make_planner(tmp_path)
    item = canvas_task()
    rows = integration.canvas_rows([item])

    count, pending, _ = integration.import_canvas_and_replan([item], rows)

    assert count == 0
    assert pending == ["HW10: enter its due date to add it to the planner."]
    assert planner_store.load_inputs("local").tasks == []

    rows[0][3] = (datetime.now(integration.timezone).date() + timedelta(days=2)).isoformat()
    count, pending, schedule = integration.import_canvas_and_replan([item], rows)

    assert count == 1
    assert pending == []
    assert "Save your availability" in schedule["message"]
    saved_task = planner_store.load_inputs("local").tasks[0]
    assert saved_task.due_at.hour == 23
    assert saved_task.due_at.minute == 59
    assert saved_task.due_time_assumed is True
    assert saved_task.effort_minutes == 90


def test_canvas_import_replans_board_using_saved_availability(tmp_path):
    integration, board, planner_store = make_planner(tmp_path)
    today = datetime.now(integration.timezone).date()
    due_date = today + timedelta(days=2)
    integration.save_preferences(
        today.isoformat(),
        due_date.isoformat(),
        ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"],
        "08:00",
        "21:00",
        240,
        30,
        120,
        9,
        22,
        7,
    )
    item = canvas_task(
        due_at=datetime.combine(due_date, datetime.min.time(), integration.timezone)
        .replace(hour=23, minute=59)
    )

    count, pending, schedule = integration.import_canvas_and_replan(
        [item], integration.canvas_rows([item])
    )

    assert count == 1
    assert pending == []
    assert schedule["saved"] is True
    assert planner_store.load_inputs("local").tasks[0].task_id == item.planning_task_id
    assert any(not event["completed"] for event in board.load_events())

    explicit_replan = integration.replan_saved_schedule()
    assert explicit_replan["saved"] is True
    assert "Replanned" in explicit_replan["message"]


def test_chat_assignment_uses_assumed_deadline_and_solver_chosen_blocks(tmp_path):
    integration, board, planner_store = make_planner(tmp_path)
    today = datetime.now(integration.timezone).date()
    due_date = today + timedelta(days=2)
    integration.save_preferences(
        today.isoformat(),
        due_date.isoformat(),
        ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"],
        "08:00",
        "21:00",
        240,
        30,
        120,
        9,
        22,
        7,
    )

    result = integration.add_assignment_and_replan(
        title="HW10",
        due_at=f"{due_date.isoformat()} 21:00",
        effort_minutes=None,
        due_time_assumed=True,
    )

    assert result["saved"] is True
    assert "90-minute starting estimate" in result["message"]
    assert "deadline time assumed" in result["message"]
    task = planner_store.load_inputs("local").tasks[0]
    assert task.title == "HW10"
    assert task.effort_minutes == 90
    assert task.due_at.hour == 21
    assert task.due_time_assumed is True
    assert any(not event["completed"] for event in board.load_events())
