import sqlite3

from ui.board_storage import BoardStore


def make_event(event_id, task_id, title, start, end, completed=False, actual=None):
    return {
        "id": event_id,
        "task_id": task_id,
        "calibration_key": "course:essay",
        "title": title,
        "start": start,
        "end": end,
        "type": "Study",
        "completed": completed,
        "actual_minutes": actual,
    }


def test_board_round_trip_and_effort_history_waits_for_all_blocks(tmp_path):
    store = BoardStore(tmp_path / "board.sqlite3")
    store.load_or_initialize([])
    pending = [
        make_event("block-a", "task-a", "Essay", "2027-09-06T09:00", "2027-09-06T10:00"),
        make_event("block-b", "task-a", "Essay", "2027-09-07T09:00", "2027-09-07T10:00"),
    ]
    store.save_events(pending)

    partly_done = [
        {**pending[0], "completed": True, "actual_minutes": 40},
        pending[1],
    ]
    store.save_events(partly_done)
    assert store.effort_history("course:essay") == []

    all_done = [
        partly_done[0],
        {**pending[1], "completed": True, "actual_minutes": 55},
    ]
    store.save_events(all_done)
    store.save_events(all_done)

    assert store.load_events() == all_done
    assert store.effort_history("course:essay") == [95]


def test_existing_board_schema_is_migrated_without_losing_events(tmp_path):
    path = tmp_path / "old-board.sqlite3"
    with sqlite3.connect(path) as db:
        db.execute(
            "CREATE TABLE board_events ("
            "id TEXT PRIMARY KEY, title TEXT NOT NULL, start TEXT NOT NULL, "
            "end TEXT NOT NULL, event_type TEXT NOT NULL, completed INTEGER NOT NULL, "
            "actual_minutes INTEGER)"
        )
        db.execute(
            "INSERT INTO board_events VALUES (?, ?, ?, ?, ?, ?, ?)",
            ("legacy", "Class", "2027-09-06T13:00", "2027-09-06T14:00", "Commitment", 0, None),
        )

    store = BoardStore(path)
    saved = store.load_or_initialize(
        [make_event("sample", None, "Sample", "2027-09-07T09:00", "2027-09-07T10:00")]
    )
    assert len(saved) == 1
    assert saved[0]["id"] == "legacy"
    assert saved[0]["task_id"] is None
    assert saved[0]["calibration_key"] is None
