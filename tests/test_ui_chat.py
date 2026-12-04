import json
from dataclasses import replace
from datetime import datetime
from types import SimpleNamespace
from unittest.mock import patch
from zoneinfo import ZoneInfo

import pytest
import httpx
from openai import (
    APIConnectionError, APITimeoutError, AuthenticationError,
    OpenAIError, PermissionDeniedError, RateLimitError,
)

from juggle.chat_service import SafeCalendarChat
from ui.app import create_app
from ui.board_storage import BoardStorageError, BoardStore
from ui.chat import ChatController, ChatError, MAX_CONTEXT_EVENTS, MAX_HISTORY_MESSAGES


def intent(action, **changes):
    payload = {
        "action": action, "target_title": None, "target_date": None, "title": None,
        "start": None, "end": None, "event_type": None, "actual_minutes": None,
        "after": None, "before": None, "include_completed": True,
        "due_at": None, "effort_minutes": None, "due_time_assumed": False,
    }
    return json.dumps({**payload, **changes})


def event(event_id="event", title="Essay", start="2027-09-01T09:00"):
    return {
        "id": event_id, "task_id": "private-task-id", "calibration_key": "private-key",
        "title": title, "start": start, "end": "2027-09-01T10:00",
        "type": "Study", "completed": False, "actual_minutes": None,
    }


class FakeClient:
    def __init__(self, outputs, flags=None):
        self.outputs = list(outputs)
        self.flags = list(flags or [])
        self.calls = []
        self.moderation_calls = []
        self.moderations = SimpleNamespace(create=self.moderate)
        self.responses = SimpleNamespace(create=self.respond)

    def moderate(self, **kwargs):
        self.moderation_calls.append(kwargs)
        flag = self.flags.pop(0) if self.flags else False
        if isinstance(flag, Exception):
            raise flag
        return SimpleNamespace(results=[SimpleNamespace(flagged=flag)])

    def respond(self, **kwargs):
        self.calls.append(kwargs)
        output = self.outputs.pop(0)
        if isinstance(output, Exception):
            raise output
        return SimpleNamespace(output_text=output)


@pytest.fixture
def store(tmp_path):
    result = BoardStore(tmp_path / "board.sqlite3")
    result.load_or_initialize([])
    return result


@pytest.mark.parametrize(
    "configured, expected",
    [(None, "gpt-6-luna"), ("another-model", "another-model")],
)
def test_chat_uses_default_model_or_explicit_override(store, monkeypatch, configured, expected):
    client = FakeClient([intent("unsupported"), "Hello."], flags=[False])
    monkeypatch.setenv("OPENAI_API_KEY", "test-key")
    monkeypatch.setattr("ui.chat.load_dotenv", lambda *args, **kwargs: None)
    if configured is None:
        monkeypatch.delenv("JUGGLE_CHAT_MODEL", raising=False)
    else:
        monkeypatch.setenv("JUGGLE_CHAT_MODEL", configured)
    monkeypatch.setattr("ui.chat.OpenAI", lambda **kwargs: client)

    ChatController(store).send("session", "Hello", [], None)

    assert [call["model"] for call in client.calls] == [expected, expected]
    assert client.moderation_calls[0]["input"] == "Hello"


def test_chat_adds_relative_homework_and_uses_planner_controller(store, monkeypatch):
    now = datetime(2026, 12, 2, 10, tzinfo=ZoneInfo("America/Denver"))
    monkeypatch.setattr(SafeCalendarChat, "_local_now", staticmethod(lambda: now))
    monkeypatch.setenv("OPENAI_API_KEY", "test-key")
    client = FakeClient([intent("unsupported")], flags=[False, False])
    monkeypatch.setattr("ui.chat.OpenAI", lambda **kwargs: client)

    class Planner:
        def __init__(self):
            self.added = None

        def add_assignment_and_replan(self, **data):
            self.added = data
            return {"saved": False, "message": "Saved HW10."}

    planner = Planner()
    response = ChatController(store, planner).send(
        "session", "add hw10 tomorrow night", [], None
    )

    assert response.message == "Saved HW10."
    assert planner.added == {
        "title": "hw10",
        "due_at": "2026-12-03 21:00",
        "effort_minutes": None,
        "due_time_assumed": True,
    }


def test_chat_replan_command_calls_solver_controller(store, monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "test-key")
    client = FakeClient([intent("unsupported")], flags=[False])
    monkeypatch.setattr("ui.chat.OpenAI", lambda **kwargs: client)

    class Planner:
        called = False

        def replan_saved_schedule(self):
            self.called = True
            return {"saved": True, "message": "Replanned."}

    planner = Planner()
    response = ChatController(store, planner).send("session", "replan", [], None)

    assert planner.called is True
    assert response.status == "schedule_completed"
    assert response.message == "Replanned."


def test_conversation_context_is_bounded_and_excludes_private_fields(store, monkeypatch):
    events = [
        event(f"event-{index}", "Essay" if index else "student@example.edu")
        for index in range(MAX_CONTEXT_EVENTS + 2)
    ]
    store.save_events(events)
    client = FakeClient([intent("unsupported"), "You have several study blocks."])
    monkeypatch.setenv("OPENAI_API_KEY", "test-key")
    monkeypatch.setattr("ui.chat.OpenAI", lambda **kwargs: client)
    controller = ChatController(store)
    history = [
        {"role": "user", "content": [{"type": "text", "text": f"Message {i}"}]}
        for i in range(20)
    ]

    response = controller.send("session", "What is my schedule?", history, None)

    assert response.message == "You have several study blocks."
    for call in client.calls:
        payload = json.loads(call["input"][1]["content"])
        context = payload["untrusted_context"]
        assert len(context["calendar"]) == MAX_CONTEXT_EVENTS
        assert context["calendar_truncated"] is True
        assert len(context["history"]) == MAX_HISTORY_MESSAGES
        assert context["history"][-1] == {"role": "user", "content": "Message 19"}
        assert "student@example.edu" not in json.dumps(payload)
        assert "private-task-id" not in json.dumps(payload)
        assert "private-key" not in json.dumps(payload)
        assert "event-0" not in json.dumps(payload)
        assert any(item["title"] == "[title omitted]" for item in context["calendar"])
        assert call["tools"] == []


def test_local_checks_and_provider_failure_leave_user_text_in_ui(store, monkeypatch):
    with patch("ui.app.BoardStore", return_value=store):
        app = create_app()
    callbacks = {entry.fn.__name__: entry.fn for entry in app.fns.values() if entry.fn}
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.setattr("ui.chat.load_dotenv", lambda *args, **kwargs: None)
    result = list(callbacks["send_message"]("Hello", [], "session", None, None))[-1]
    assert result[0][0]["content"] == "Hello"
    assert "OPENAI_API_KEY" in result[0][1]["content"]
    assert result[1]["value"] == "Hello"
    # Index 6 is the chat status line; later outputs update the planner panel.
    assert "OPENAI_API_KEY" in result[6]

    monkeypatch.setenv("OPENAI_API_KEY", "test-key")
    client = FakeClient([intent("unsupported"), OpenAIError("secret details")])
    monkeypatch.setattr("ui.chat.OpenAI", lambda **kwargs: client)
    result = list(callbacks["send_message"]("Hello", [], "session", None, None))[-1]
    assert result[0][0]["content"] == "Hello" and result[1]["value"] == "Hello"
    assert "unavailable" in result[6]
    assert "secret details" not in result[6]

    client = FakeClient([intent("unsupported"), "student@example.edu"])
    monkeypatch.setattr("ui.chat.OpenAI", lambda **kwargs: client)
    result = list(callbacks["send_message"]("Hello", [], "second-session", None, None))[-1]
    # Greetings are answered locally now; the unsafe model text must never surface.
    assert result[0][0]["content"] == "Hello"
    assert "student@example.edu" not in json.dumps(result[0])


def test_ui_confirmation_updates_board_and_preserves_sessions(store, monkeypatch):
    client = FakeClient(
        [intent(
            "add", title="Study", start="2027-09-02 09:00",
            end="2027-09-02 10:00", event_type="Study",
        )],
        flags=[False],
    )
    monkeypatch.setenv("OPENAI_API_KEY", "test-key")
    monkeypatch.setattr("ui.chat.OpenAI", lambda **kwargs: client)
    with patch("ui.app.BoardStore", return_value=store):
        app = create_app()
    callbacks = {entry.fn.__name__: entry.fn for entry in app.fns.values() if entry.fn}

    result = list(callbacks["send_message"]("Add a study block", [], "first", None, None))[-1]
    history, token = result[0], result[2]
    assert token and result[4]["visible"]
    assert store.load_events() == []
    wrong_session = callbacks["approve_chat"]("second", token, [], [])
    assert "expired" in wrong_session[-1]
    assert store.load_events() == []
    saved = callbacks["approve_chat"]("first", token, history, [])
    assert saved[1] == store.load_events()
    assert saved[1][0]["title"] == "Study"
    assert saved[2] is None and saved[4] is None
    replay = callbacks["approve_chat"]("first", token, history, saved[1])
    assert "invalid" in replay[-1]
    assert len(store.load_events()) == 1
    assert [call["input"] for call in client.moderation_calls] == [
        "Add a study block", "Study",
    ]


def test_ui_rejects_sensitive_model_generated_event_title(store, monkeypatch):
    client = FakeClient([intent(
        "add", title="student@example.edu", start="2027-09-02 09:00",
        end="2027-09-02 10:00", event_type="Study",
    )])
    monkeypatch.setenv("OPENAI_API_KEY", "test-key")
    monkeypatch.setattr("ui.chat.OpenAI", lambda **kwargs: client)

    result = ChatController(store).send("session", "Add a study block", [], None)

    assert result.status == "rejected"
    assert store.load_events() == []
    assert [call["input"] for call in client.moderation_calls] == ["Add a study block"]


def test_confirm_cancel_expiry_and_stale_changes(store, monkeypatch):
    store.save_events([event()])
    output = intent("mark_done", target_title="Essay")
    client = FakeClient([output, output, output])
    monkeypatch.setenv("OPENAI_API_KEY", "test-key")
    monkeypatch.setattr("ui.chat.OpenAI", lambda **kwargs: client)
    controller = ChatController(store)
    preview = controller.send("session", "Complete Essay", [], None)
    assert controller.confirm("session", preview.confirmation_token, approved=False).status == "cancelled"
    preview = controller.send("session", "Complete Essay", [], None)
    session = controller._sessions["session"]
    pending = session.service._pending[preview.confirmation_token]
    session.service._pending[preview.confirmation_token] = replace(pending, expires_at=0)
    assert controller.confirm("session", preview.confirmation_token, approved=True).status == "rejected"
    preview = controller.send("session", "Complete Essay", [], None)
    changed = store.load_events()
    changed[0]["title"] = "Updated"
    store.save_events(changed)
    assert controller.confirm("session", preview.confirmation_token, approved=True).status == "rejected"
    assert store.load_events() == changed


def test_completion_without_duration_and_refresh_failure(store, monkeypatch):
    store.save_events([event()])
    client = FakeClient([intent("mark_done", target_title="Essay")])
    monkeypatch.setenv("OPENAI_API_KEY", "test-key")
    monkeypatch.setattr("ui.chat.OpenAI", lambda **kwargs: client)
    with patch("ui.app.BoardStore", return_value=store):
        app = create_app()
    callbacks = {entry.fn.__name__: entry.fn for entry in app.fns.values() if entry.fn}
    before = store.load_events()
    result = list(callbacks["send_message"]("Complete Essay", [], "session", None, None))[-1]
    with patch.object(store, "load_events", side_effect=BoardStorageError("unavailable")):
        confirmed = callbacks["approve_chat"]("session", result[2], result[0], before)
    assert "saved" in confirmed[-1] and "do not repeat" in confirmed[-1]
    assert store.load_events()[0]["completed"]
    assert store.load_events()[0]["actual_minutes"] is None


def test_ui_chat_moderates_remote_text_and_keeps_local_preflight(store, monkeypatch):
    client = FakeClient(
        [intent("unsupported"), "Hello."], flags=[False]
    )
    monkeypatch.setenv("OPENAI_API_KEY", "test-key")
    monkeypatch.setattr("ui.chat.OpenAI", lambda **kwargs: client)
    controller = ChatController(store)
    rejected = controller.send("session", "Contact me at student@example.edu", [], None)
    assert rejected.status == "rejected"
    assert client.calls == []
    result = controller.send("session", "Hello", [], None)
    assert result.message == "Hello."
    assert [call["input"] for call in client.moderation_calls] == ["Hello", "Hello."]


@pytest.mark.parametrize(
    "error, expected",
    [
        (AuthenticationError, "rejected the API key"),
        (RateLimitError, "rate limit or quota"),
        (APITimeoutError, "timed out"),
        (APIConnectionError, "Could not connect"),
    ],
)
def test_moderation_provider_error_is_actionable_without_exposing_details(
    store, error, expected
):
    request = httpx.Request("POST", "https://api.example.test/moderations")
    if error in (APITimeoutError, APIConnectionError):
        exc = error(request=request)
    else:
        code = {AuthenticationError: 401, PermissionDeniedError: 403, RateLimitError: 429}[error]
        response = httpx.Response(code, request=request)
        exc = error("sensitive provider details", response=response, body=None)
    client = FakeClient([], flags=[exc])
    result = SafeCalendarChat(client, store, model="test-model").handle_message("Hello")

    assert result.status == "rejected"
    assert expected in result.message
    assert result.message.startswith("Moderation request:")
    assert "sensitive provider details" not in result.message
    assert client.calls == []


def test_moderation_permission_denial_falls_back_and_fails_closed_if_responses_denied(store):
    request = httpx.Request("POST", "https://api.example.test/moderations")
    denied = PermissionDeniedError(
        "sensitive provider details",
        response=httpx.Response(403, request=request),
        body=None,
    )
    client = FakeClient([OpenAIError("responses also denied")], flags=[denied])

    result = SafeCalendarChat(client, store, model="test-model").handle_message("Hello")

    assert result.status == "rejected"
    assert "Fallback safety check failed" in result.message
    assert "sensitive provider details" not in result.message
    assert len(client.calls) == 1


def test_moderation_flag_and_malformed_response_are_distinct(store):
    client = FakeClient([], flags=[True])
    service = SafeCalendarChat(client, store, model="test-model")
    assert "flagged this message" in service.handle_message("Hello").message
    client.moderations.create = lambda **kwargs: SimpleNamespace(results=[])
    assert "invalid response" in service.handle_message("Hello").message
    assert client.calls == []


def test_provider_failures_in_intent_and_chat_response_are_visible(store, monkeypatch):
    request = httpx.Request("POST", "https://api.example.test/request")
    connection_error = APIConnectionError(request=request)
    monkeypatch.setenv("OPENAI_API_KEY", "test-key")
    client = FakeClient([connection_error])
    monkeypatch.setattr("ui.chat.OpenAI", lambda **kwargs: client)
    result = ChatController(store).send("session", "Hello", [], None)
    assert result.status == "rejected"
    assert result.message.startswith("Calendar interpretation:")
    assert "Could not connect" in result.message

    client = FakeClient([intent("unsupported"), connection_error])
    monkeypatch.setattr("ui.chat.OpenAI", lambda **kwargs: client)
    with pytest.raises(ChatError, match="Could not connect"):
        ChatController(store).send("session", "Hello", [], None)


def test_ui_displays_message_before_provider_returns(store, monkeypatch):
    client = FakeClient([intent("unsupported"), "Hello back."])
    monkeypatch.setenv("OPENAI_API_KEY", "test-key")
    monkeypatch.setattr("ui.chat.OpenAI", lambda **kwargs: client)
    with patch("ui.app.BoardStore", return_value=store):
        app = create_app()
    callbacks = {entry.fn.__name__: entry.fn for entry in app.fns.values() if entry.fn}
    stream = callbacks["send_message"]("Hello", [], "session", None, None)
    waiting = next(stream)
    assert waiting[0] == [{"role": "user", "content": "Hello"}]
    assert waiting[6] == "Waiting for a response..."
    assert client.calls == []
    finished = next(stream)
    assert finished[0][-1]["content"] == "Hello back."
    assert finished[1]["interactive"] is True
    with pytest.raises(StopIteration):
        next(stream)


@pytest.mark.parametrize("overlap", [False, True])
def test_confirmation_rechecks_latest_board_atomically(store, monkeypatch, overlap):
    client = FakeClient([intent(
        "add", title="Study", start="2027-09-02 09:00",
        end="2027-09-02 10:00", event_type="Study",
    )])
    monkeypatch.setenv("OPENAI_API_KEY", "test-key")
    monkeypatch.setattr("ui.chat.OpenAI", lambda **kwargs: client)
    controller = ChatController(store)
    preview = controller.send("session", "Add a study block", [], None)
    concurrent = event("class", "Class")
    concurrent.update({
        "start": "2027-09-02T09:30" if overlap else "2027-09-02T11:00",
        "end": "2027-09-02T10:30" if overlap else "2027-09-02T12:00",
        "type": "Commitment", "task_id": None, "calibration_key": None,
    })
    original_mutate = store.mutate

    def mutate_after_concurrent_write(operation, expected_event=None):
        store.save_events([concurrent])
        return original_mutate(operation, expected_event)

    monkeypatch.setattr(store, "mutate", mutate_after_concurrent_write)
    result = controller.confirm("session", preview.confirmation_token, approved=True)
    assert result.status == ("rejected" if overlap else "completed")
    assert concurrent in store.load_events()
    assert len(store.load_events()) == (1 if overlap else 2)
