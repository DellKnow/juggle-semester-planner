"""Gradio layout and interactions for the standalone UI prototype."""

from datetime import date
import json
from pathlib import Path
import secrets

import gradio as gr

from .board_api import (
    add as board_add,
    delete as board_delete,
    edit as board_edit,
    get_event,
    mark_done as board_mark_done,
)
from .calendar_data import move_date, sample_events
from .calendar_view import date_range_label, render_calendar
from .board_storage import BoardStorageError, BoardStore
from .chat import ChatController, ChatError
from juggle.canvas_client import CanvasClient, CanvasClientError


UI_DIR = Path(__file__).parent


def completion_text(event):
    if not event["completed"]:
        return "Not completed."
    if event["actual_minutes"] is None:
        return "Completed."
    return f"Completed in {event['actual_minutes']} minutes."


def create_app() -> gr.Blocks:
    today = date.today()
    board_store = BoardStore()
    chat_controller = ChatController(board_store)
    with gr.Blocks(title="Juggle UI prototype") as app:
        events = gr.State(
            value=lambda: board_store.load_or_initialize(
                sample_events(date.today())
            )
        )
        selected_date = gr.State(today)
        selected_event = gr.State(None)
        chat_session = gr.State(
            value=lambda: secrets.token_urlsafe(24),
            delete_callback=chat_controller.clear_session,
        )
        pending_confirmation = gr.State(None)

        gr.Markdown(
            "# Juggle\n"
            "**Prototype:** local saved schedule, read-only Canvas To-do import, and OpenAI chat."
        )
        with gr.Row():
            with gr.Column(scale=3, min_width=360):
                gr.Markdown("## Schedule")
                with gr.Row():
                    view = gr.Dropdown(
                        ["Day", "Week", "Month"], value="Week",
                        label="View", container=False, filterable=False,
                        allow_custom_value=False, scale=0, min_width=140,
                    )
                with gr.Row(equal_height=True):
                    today_button = gr.Button("Today", size="sm", scale=0, min_width=60)
                    previous = gr.Button("<", size="sm", scale=0, min_width=40, elem_id="calendar-previous")
                    gr.Markdown(
                        value=date_range_label, inputs=[selected_date, view],
                        scale=3, min_width=180,
                    )
                    next_button = gr.Button(">", size="sm", scale=0, min_width=40, elem_id="calendar-next")
                    add_button = gr.Button("+", size="sm", scale=0, min_width=40, elem_id="calendar-add", variant="primary")
                    refresh_button = gr.Button("Refresh", size="sm", scale=0, min_width=65)
                calendar = gr.HTML(
                    value=render_calendar,
                    inputs=[events, selected_date, view],
                    css_template=(UI_DIR / "calendar.css").read_text(encoding="utf-8"),
                    js_on_load=(UI_DIR / "calendar.js").read_text(encoding="utf-8"),
                )

                with gr.Accordion("Canvas To-do", open=False):
                    gr.Markdown(
                        "Read-only import for your own local Canvas account. Enter your "
                        "site URL and access token; use the exact HTTPS host from your "
                        "school Canvas page. The token is cleared after the request "
                        "and is not written to disk or schedule data."
                    )
                    canvas_url = gr.Textbox(
                        label="Canvas site URL",
                        placeholder="https://canvas.yourschool.edu",
                    )
                    canvas_token = gr.Textbox(
                        label="Canvas access token",
                        placeholder="Paste your own token",
                        type="password",
                    )
                    load_canvas_button = gr.Button("Load Canvas To-do")
                    canvas_status = gr.Markdown()
                    canvas_table = gr.Dataframe(
                        headers=["Course ID", "Type", "Assignment", "Due"],
                        datatype=["str", "str", "str", "str"],
                        value=[],
                        interactive=False,
                        label="Needed assignments",
                    )
            with gr.Column(scale=2, min_width=300):
                gr.Markdown("## Chat")
                gr.Markdown(
                    "Chat messages, recent conversation, and up to 100 schedule items "
                    "(including Canvas-derived event titles and times) are sent to OpenAI. "
                    "Canvas tokens and source IDs stay local. API charges may apply."
                )
                gr.Markdown(
                    "**Safety:** This chat does not use the OpenAI moderation endpoint. "
                    "Local checks are limited and may not detect harmful content."
                )
                chatbot = gr.Chatbot(label="Conversation", height=400)
                message = gr.Textbox(label="Message", placeholder="Type a message")
                send = gr.Button("Send")
                chat_status = gr.Markdown()
                with gr.Group(visible=False) as confirmation_group:
                    gr.Markdown("Review the proposed calendar change:")
                    confirmation_preview = gr.JSON(label="Proposed change")
                    with gr.Row():
                        confirm_button = gr.Button("Confirm", variant="primary")
                        cancel_button = gr.Button("Cancel")

        status = gr.Markdown()
        with gr.Group(visible=False) as details:
            gr.Markdown("## Event details")
            with gr.Row():
                title = gr.Textbox(label="Title")
                event_type = gr.Dropdown(
                    ["Study", "Commitment"], value="Study", label="Type",
                )
            with gr.Row():
                start = gr.Textbox(label="Start (YYYY-MM-DD HH:MM)")
                end = gr.Textbox(label="End (YYYY-MM-DD HH:MM)")
            completion = gr.Markdown()
            with gr.Row():
                actual_minutes = gr.Number(label="Actual minutes (optional)", minimum=1, precision=0)
                save = gr.Button("Save", variant="primary")
                complete = gr.Button("Mark complete")
                delete = gr.Button("Delete", variant="stop")
                close = gr.Button("Close")

        detail_outputs = [
            selected_event, details, title, start, end, event_type,
            actual_minutes, completion, delete, complete, status,
        ]

        def show_event(event):
            return (
                event["id"], gr.update(visible=True), event["title"],
                event["start"].replace("T", " "), event["end"].replace("T", " "),
                event["type"], event["actual_minutes"], completion_text(event),
                gr.update(visible=True),
                gr.update(visible=event["type"] == "Study"), "",
            )

        def new_event():
            return (
                None, gr.update(visible=True), "", "", "", "Study", None, "",
                gr.update(visible=False), gr.update(visible=False), "",
            )

        def save_details(event_list, event_id, name, start_text, end_text, kind):
            try:
                if event_id is None:
                    updated, saved_id = board_store.mutate(
                        lambda current: board_add(current, name, start_text, end_text, kind)
                    )
                else:
                    expected = get_event(event_list, event_id)
                    updated, saved_id = board_store.mutate(
                        lambda current: board_edit(
                            current, event_id, name, start_text, end_text, kind
                        ),
                        expected,
                    )
            except (ValueError, BoardStorageError) as exc:
                return (
                    event_list, event_id, *(gr.update() for _ in detail_outputs[1:-1]),
                    f"**Could not save:** {exc}",
                )
            saved = next(event for event in updated if event["id"] == saved_id)
            return (updated, *show_event(saved)[:-1], "Event saved to the local board.")

        def delete_event(event_list, event_id):
            try:
                expected = get_event(event_list, event_id)
                updated, _ = board_store.mutate(
                    lambda current: (board_delete(current, event_id), None), expected
                )
            except (ValueError, BoardStorageError) as exc:
                return event_list, event_id, gr.update(), f"**Could not delete:** {exc}"
            return (
                updated, None, gr.update(visible=False),
                "Event removed from the local board.",
            )

        def mark_complete(event_list, event_id, minutes):
            try:
                expected = get_event(event_list, event_id)
                updated, _ = board_store.mutate(
                    lambda current: (board_mark_done(current, event_id, minutes), None),
                    expected,
                )
            except (ValueError, BoardStorageError) as exc:
                return event_list, gr.update(), f"**Could not complete:** {exc}"
            return updated, completion_text(get_event(updated, event_id)), "Completion saved to the local board."

        def refresh_schedule(event_list):
            try:
                updated = board_store.load_events()
            except BoardStorageError as exc:
                return event_list, gr.update(), gr.update(), f"**Could not refresh:** {exc}"
            return updated, None, gr.update(visible=False), "Schedule refreshed."

        def load_canvas_todo(base_url, access_token):
            try:
                tasks = CanvasClient(base_url, access_token).fetch_todo()
            except CanvasClientError as exc:
                return [], f"**Canvas import failed:** {exc}", gr.update(value="")
            except Exception:
                return (
                    [],
                    "**Canvas import failed:** unexpected error; check the URL and try again.",
                    gr.update(value=""),
                )

            rows = [
                [
                    task.source_course_id,
                    task.kind.title(),
                    task.title,
                    (
                        task.due_at.strftime("%Y-%m-%d %H:%M %z")
                        if task.due_at else "No due date"
                    ),
                ]
                for task in tasks
            ]
            if not rows:
                return (
                    [],
                    "No Canvas To-do assignments currently need submission.",
                    gr.update(value=""),
                )
            return (
                rows,
                f"Loaded {len(rows)} submission items from Canvas.",
                gr.update(value=""),
            )

        def display_chat_result(result):
            output = result.message
            if result.data and result.status in ("read_only", "needs_clarification"):
                allowed = {"title", "start", "end", "type", "completed", "actual_minutes"}
                def safe_data(value):
                    if isinstance(value, list):
                        return [safe_data(item) for item in value]
                    if isinstance(value, dict):
                        if "title" in value:
                            return {key: value[key] for key in allowed if key in value}
                        return {key: safe_data(item) for key, item in value.items()}
                    return value
                output += "\n\n```json\n" + json.dumps(
                    safe_data(result.data), indent=2, ensure_ascii=False
                ).replace("`", "\\u0060") + "\n```"
            return output

        def send_message(text, history, session_id, pending, selected_id):
            if not text or not text.strip():
                yield history, text, pending, gr.update(), gr.update(), "Enter a message before sending."
                return
            if pending:
                yield history, text, pending, gr.update(), gr.update(), "Confirm or cancel the pending change first."
                return
            submitted = (history or []) + [{"role": "user", "content": text.strip()}]
            yield submitted, gr.update(interactive=False), pending, gr.update(), gr.update(), "Waiting for a response..."
            try:
                result = chat_controller.send(session_id, text, history, selected_id)
            except (ChatError, BoardStorageError) as exc:
                error = f"**Chat unavailable:** {exc}"
                yield submitted + [{"role": "assistant", "content": error}], gr.update(value=text, interactive=True), pending, gr.update(), gr.update(), error
                return
            if result.status == "rejected":
                yield submitted + [{"role": "assistant", "content": result.message}], gr.update(value=text, interactive=True), pending, gr.update(), gr.update(), result.message
                return
            token = result.confirmation_token
            yield (
                submitted + [{"role": "assistant", "content": display_chat_result(result)}],
                gr.update(value="", interactive=True),
                token,
                result.data if token else None,
                gr.update(visible=bool(token)),
                "",
            )

        def confirm_chat(session_id, token, history, event_list, approved):
            try:
                result = chat_controller.confirm(session_id, token, approved=approved)
            except (ChatError, BoardStorageError) as exc:
                return (
                    (history or []) + [{"role": "assistant", "content": str(exc)}],
                    event_list, None, gr.update(visible=False), gr.update(), gr.update(),
                    "**Confirmation failed:** " + str(exc),
                )
            updated = event_list
            selected = gr.update()
            detail_visibility = gr.update()
            notice = result.message
            if result.status == "completed":
                selected = None
                detail_visibility = gr.update(visible=False)
                try:
                    updated = board_store.load_events()
                except BoardStorageError:
                    notice = (
                        "The change was saved, but the calendar could not be refreshed. "
                        "Use Refresh; do not repeat the change."
                    )
            return (
                (history or []) + [{"role": "assistant", "content": notice}],
                updated, None, gr.update(visible=False), selected, detail_visibility, notice,
            )

        def approve_chat(session_id, token, history, event_list):
            return confirm_chat(session_id, token, history, event_list, True)

        def cancel_chat(session_id, token, history, event_list):
            return confirm_chat(session_id, token, history, event_list, False)

        def select_calendar_event(event_list, evt: gr.EventData):
            event_id = getattr(evt, "event_id", None)
            try:
                event = get_event(event_list, event_id)
            except ValueError as exc:
                raise gr.Error(
                    "That event no longer exists. Please select another event."
                ) from exc
            return show_event(event)

        previous.click(lambda day, mode: move_date(day, mode, -1), [selected_date, view], selected_date)
        next_button.click(lambda day, mode: move_date(day, mode, 1), [selected_date, view], selected_date)
        today_button.click(date.today, outputs=selected_date)
        refresh_button.click(
            refresh_schedule, [events], [events, selected_event, details, status]
        )
        add_button.click(new_event, outputs=detail_outputs)
        close.click(lambda: (None, gr.update(visible=False), ""), outputs=[selected_event, details, status])
        save.click(
            save_details, [events, selected_event, title, start, end, event_type],
            [events, *detail_outputs],
        )
        delete.click(delete_event, [events, selected_event], [events, selected_event, details, status])
        complete.click(mark_complete, [events, selected_event, actual_minutes], [events, completion, status])
        load_canvas_button.click(
            load_canvas_todo,
            inputs=[canvas_url, canvas_token],
            outputs=[canvas_table, canvas_status, canvas_token],
        )
        chat_inputs = [message, chatbot, chat_session, pending_confirmation, selected_event]
        chat_outputs = [chatbot, message, pending_confirmation, confirmation_preview, confirmation_group, chat_status]
        send.click(send_message, chat_inputs, chat_outputs)
        message.submit(send_message, chat_inputs, chat_outputs)
        confirm_outputs = [chatbot, events, pending_confirmation, confirmation_group, selected_event, details, chat_status]
        confirm_button.click(
            approve_chat,
            [chat_session, pending_confirmation, chatbot, events], confirm_outputs,
        )
        cancel_button.click(
            cancel_chat,
            [chat_session, pending_confirmation, chatbot, events], confirm_outputs,
        )
        calendar.click(select_calendar_event, inputs=events, outputs=detail_outputs)

    return app
