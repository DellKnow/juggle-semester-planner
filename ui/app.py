"""Gradio layout and interactions for the standalone UI prototype."""

from datetime import datetime
from html import escape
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
from .planner_integration import PlannerIntegration, PlannerIntegrationError
from juggle.canvas_client import CanvasClient, CanvasClientError
from juggle.planner_store import PlannerStorageError


UI_DIR = Path(__file__).parent


def completion_text(event):
    if not event["completed"]:
        return "Not completed."
    if event["actual_minutes"] is None:
        return "Completed."
    return f"Completed in {event['actual_minutes']} minutes."


def create_app() -> gr.Blocks:
    board_store = BoardStore()
    planner_controller = PlannerIntegration(board_store)
    chat_controller = ChatController(board_store, planner_controller)
    today = datetime.now(planner_controller.timezone).date()
    planner_defaults = planner_controller.preference_defaults(today)
    with gr.Blocks(title="Juggle UI prototype") as app:
        events = gr.State(
            value=lambda: board_store.load_or_initialize(
                sample_events(datetime.now(planner_controller.timezone).date())
            )
        )
        selected_date = gr.State(today)
        selected_event = gr.State(None)
        chat_session = gr.State(
            value=lambda: secrets.token_urlsafe(24),
            delete_callback=chat_controller.clear_session,
        )
        pending_confirmation = gr.State(None)
        planner_task_snapshot = gr.State(planner_controller.task_snapshot())
        triage_options = gr.State([])
        triage_request = gr.State(None)

        gr.Markdown(
            "# Juggle\n"
            "**Prototype:** locally saved schedule, Canvas and syllabus task import, "
            "verified planning, and OpenAI chat."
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
                        "Read your own Canvas To-do list. The token is cleared after the "
                        "request and is never saved. Due-dated assignments are imported "
                        "automatically with a 90-minute starting estimate. Edit saved "
                        "deadlines or estimates in the Planner section."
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
                        headers=["Course ID", "Type", "Assignment", "Due", "Effort (min)"],
                        datatype=["str", "str", "str", "str", "number"],
                        value=[],
                        interactive=False,
                        type="array",
                        label="Canvas assignments read",
                    )

                with gr.Accordion("Planner: syllabus, preferences, schedule", open=False):
                    gr.Markdown(
                        "Syllabus PDFs are checked locally, direct identifiers are redacted, "
                        "and source-backed task fields are saved locally. The PDF text is "
                        "sent to OpenAI for structured extraction. Recording actual minutes "
                        "when completing study blocks feeds effort calibration for later replans."
                    )
                    with gr.Row():
                        syllabus_file = gr.File(
                            label="Syllabus PDF", file_types=[".pdf"], type="filepath"
                        )
                        import_syllabus_button = gr.Button("Extract syllabus tasks")
                    syllabus_status = gr.Markdown()
                    gr.Markdown(
                        "Set or correct each assignment deadline and estimate below. "
                        "Times use your configured local timezone."
                    )
                    planner_tasks_table = gr.Dataframe(
                        headers=[
                            "Assignment", "Due date (YYYY-MM-DD)", "Due time (HH:MM 24-hour)",
                            "Effort (min)", "Time assumed",
                        ],
                        datatype=["str", "str", "str", "number", "str"],
                        value=planner_controller.task_rows(),
                        interactive=True,
                        type="array",
                        label="Saved assignments",
                    )
                    with gr.Row():
                        refresh_tasks_button = gr.Button("Reload saved assignments")
                        save_tasks_button = gr.Button("Save assignment details")
                    planner_tasks_status = gr.Markdown()

                    gr.Markdown("### Planning window and availability")
                    with gr.Row():
                        plan_start = gr.Textbox(
                            label="Start date (YYYY-MM-DD)", value=planner_defaults[0]
                        )
                        plan_end = gr.Textbox(
                            label="End date (YYYY-MM-DD)",
                            value=planner_defaults[1],
                        )
                    available_days = gr.CheckboxGroup(
                        choices=["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"],
                        value=planner_defaults[2],
                        label="Available days",
                    )
                    with gr.Row():
                        available_from = gr.Textbox(
                            label="Available from (HH:MM)", value=planner_defaults[3]
                        )
                        available_until = gr.Textbox(
                            label="Available until (HH:MM)", value=planner_defaults[4]
                        )

                    gr.Markdown("### User profile")
                    with gr.Row():
                        daily_limit = gr.Number(
                            label="Daily study limit (minutes)", value=planner_defaults[5], precision=0
                        )
                        minimum_session = gr.Number(
                            label="Minimum session (minutes)", value=planner_defaults[6], precision=0
                        )
                        maximum_session = gr.Number(
                            label="Maximum session (minutes)", value=planner_defaults[7], precision=0
                        )
                    with gr.Row():
                        preferred_hour = gr.Dropdown(
                            choices=list(range(24)), value=planner_defaults[8],
                            label="Preferred start hour (24-hour)"
                        )
                        sleep_start_hour = gr.Dropdown(
                            choices=list(range(24)), value=planner_defaults[9],
                            label="Sleep starts (24-hour)"
                        )
                        sleep_end_hour = gr.Dropdown(
                            choices=list(range(24)), value=planner_defaults[10],
                            label="Sleep ends (24-hour)"
                        )
                    with gr.Row():
                        save_planner_button = gr.Button("Save planning preferences")
                        generate_schedule_button = gr.Button("Generate and save schedule", variant="primary")
                    triage_summary = gr.Markdown()
                    triage_choice = gr.Dropdown(
                        choices=[], label="Overloaded schedule alternatives",
                        interactive=False,
                    )
                    apply_triage_button = gr.Button(
                        "Apply selected alternative", interactive=False
                    )
                    planner_status = gr.Markdown()

            with gr.Column(scale=2, min_width=300):
                gr.Markdown("## Chat")
                gr.Markdown(
                    "For study work, give the assignment and its deadline; Juggle "
                    "chooses study-block times from your saved availability. Give a "
                    "start, end, and `Study` or `Commitment` only for a fixed calendar event."
                )
                gr.Markdown(
                    "Chat messages, recent conversation, and up to 100 schedule items "
                    "(including Canvas-derived event titles and times) are sent to OpenAI. "
                    "Canvas tokens and source IDs stay local. API charges may apply."
                )
                gr.Markdown(
                    "**Safety:** Direct identifiers, credentials, and detected injection "
                    "attempts are blocked locally. User messages and generated content use "
                    "OpenAI moderation; if the key cannot access that endpoint, the configured "
                    "chat model runs a strict safety check instead. Chat stops if both checks "
                    "fail. These checks reduce risk but cannot detect everything."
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

        def load_canvas_todo(base_url, access_token, event_list):
            try:
                tasks = planner_controller.fetch_canvas_todo(base_url, access_token)
                rows = planner_controller.canvas_rows(tasks)
            except CanvasClientError as exc:
                return (
                    [], f"**Canvas import failed:** {exc}", gr.update(value=""),
                    gr.update(), gr.update(), event_list, gr.update(), gr.update(),
                )
            except Exception:
                return (
                    [],
                    "**Canvas import failed:** unexpected error; check the URL and try again.",
                    gr.update(value=""),
                    gr.update(), gr.update(), event_list, gr.update(), gr.update(),
                )
            if not rows:
                return (
                    [],
                    "No Canvas To-do assignments currently need submission.",
                    gr.update(value=""),
                    gr.update(), gr.update(), event_list, gr.update(), gr.update(),
                )
            try:
                count, pending, schedule = planner_controller.import_canvas_and_replan(
                    tasks, rows
                )
                new_events = event_list
                schedule_note = schedule["message"]
                if schedule["saved"]:
                    try:
                        new_events = board_store.load_events()
                    except BoardStorageError:
                        schedule_note += " Use Refresh to reload the saved board."
                note = f"Read {len(rows)} Canvas items and added {count} due-dated assignments to the planner."
                if count:
                    note += " " + schedule_note
                if pending:
                    note += "\n\nNeeds attention:\n" + "\n".join(
                        f"- {escape(item)}" for item in pending
                    )
                return (
                    rows, note, gr.update(value=""),
                    planner_controller.task_rows(), planner_controller.task_snapshot(),
                    new_events, schedule_note,
                    f"Imported {count} Canvas assignments to local planning storage.",
                )
            except (PlannerIntegrationError, PlannerStorageError, ValueError) as exc:
                return (
                    rows, f"**Canvas tasks were not imported:** {escape(str(exc))}",
                    gr.update(value=""), gr.update(), gr.update(), event_list,
                    gr.update(), gr.update(),
                )
            except Exception:
                return (
                    rows, "**Canvas tasks were not imported:** unexpected error.",
                    gr.update(value=""), gr.update(), gr.update(), event_list,
                    gr.update(), gr.update(),
                )

        def reload_planner_tasks():
            try:
                rows = planner_controller.task_rows()
                return (
                    rows,
                    planner_controller.task_snapshot(),
                    f"Loaded {len(rows)} saved assignments.",
                )
            except Exception:
                return [], [], "**Could not load saved assignments.**"

        def save_planner_task_details(rows, snapshot):
            try:
                count = planner_controller.save_task_rows(rows, snapshot)
                return (
                    planner_controller.task_rows(),
                    planner_controller.task_snapshot(),
                    f"Saved due dates, times, and effort for {count} assignments.",
                )
            except (PlannerIntegrationError, PlannerStorageError, ValueError) as exc:
                return rows, snapshot, f"**Assignment details were not saved:** {escape(str(exc))}"
            except Exception:
                return rows, snapshot, "**Assignment details were not saved:** unexpected error."

        def import_syllabus_pdf(file_path):
            if not file_path:
                return "Choose a syllabus PDF first.", gr.update(), gr.update()
            try:
                _, build = planner_controller.import_syllabus(file_path)
                notes = [
                    f"Saved {len(build.tasks)} source-verified tasks locally.",
                    f"{len(build.pending)} item(s) need deadline clarification.",
                ]
                if build.effort_assumptions:
                    notes.append(
                        "Effort assumptions: "
                        + "; ".join(escape(item) for item in build.effort_assumptions)
                    )
                if build.pending:
                    notes.append(
                        "Needs attention: " + "; ".join(
                            f"{escape(item.title)}: {escape(item.question)}"
                            for item in build.pending
                        )
                    )
                return (
                    " ".join(notes),
                    planner_controller.task_rows(),
                    planner_controller.task_snapshot(),
                )
            except (PlannerIntegrationError, PlannerStorageError, ValueError) as exc:
                return f"**Syllabus was not imported:** {escape(str(exc))}", gr.update(), gr.update()
            except Exception:
                return "**Syllabus was not imported:** unexpected error.", gr.update(), gr.update()

        def planner_settings(*values):
            try:
                return planner_controller.save_preferences(*values)
            except (PlannerIntegrationError, PlannerStorageError, ValueError) as exc:
                return f"**Preferences were not saved:** {escape(str(exc))}"
            except Exception:
                return "**Preferences were not saved:** unexpected error."

        def generate_schedule(event_list, *values):
            try:
                result = planner_controller.replan(*values)
                updated = event_list
                if result["saved"]:
                    try:
                        updated = board_store.load_events()
                    except BoardStorageError:
                        result["message"] += " Use Refresh to reload the saved board."
                labels = [row["label"] for row in result["options"]]
                return (
                    updated,
                    None if result["saved"] else gr.update(),
                    gr.update(visible=False) if result["saved"] else gr.update(),
                    result["message"],
                    result["options"],
                    result["request"],
                    gr.update(
                        choices=labels,
                        value=labels[0] if labels else None,
                        interactive=bool(labels),
                    ),
                    result["summary"],
                    gr.update(interactive=bool(labels)),
                )
            except (PlannerIntegrationError, PlannerStorageError, ValueError) as exc:
                return (
                    event_list, gr.update(), gr.update(),
                    f"**Schedule not changed:** {escape(str(exc))}",
                    [], None, gr.update(choices=[], value=None, interactive=False),
                    "", gr.update(interactive=False),
                )
            except Exception:
                return (
                    event_list, gr.update(), gr.update(),
                    "**Schedule not changed:** unexpected planning error.",
                    [], None, gr.update(choices=[], value=None, interactive=False),
                    "", gr.update(interactive=False),
                )

        def apply_schedule_option(label, options, request_data, event_list, *values):
            try:
                selected = next(row for row in options if row["label"] == label)
                notice = planner_controller.apply_option(
                    selected["option"], request_data, *values
                )
                updated = event_list
                try:
                    updated = board_store.load_events()
                except BoardStorageError:
                    notice += " Use Refresh to reload the saved board."
                return (
                    updated, None, gr.update(visible=False), notice,
                    [], None, gr.update(choices=[], value=None, interactive=False),
                    "", gr.update(interactive=False),
                )
            except (StopIteration, PlannerIntegrationError, PlannerStorageError, ValueError) as exc:
                message = (
                    "Choose a listed alternative."
                    if isinstance(exc, StopIteration)
                    else str(exc)
                )
                return (
                    event_list, gr.update(), gr.update(),
                    f"**Alternative not applied:** {escape(message)}",
                    [], None, gr.update(choices=[], value=None, interactive=False),
                    "", gr.update(interactive=False),
                )
            except Exception:
                return (
                    event_list, gr.update(), gr.update(),
                    "**Alternative not applied:** unexpected planning error.",
                    [], None, gr.update(choices=[], value=None, interactive=False),
                    "", gr.update(interactive=False),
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

        def send_message(text, history, session_id, pending, selected_id, event_list):
            if not text or not text.strip():
                yield history, text, pending, gr.update(), gr.update(), event_list, "Enter a message before sending."
                return
            if pending:
                yield history, text, pending, gr.update(), gr.update(), event_list, "Confirm or cancel the pending change first."
                return
            submitted = (history or []) + [{"role": "user", "content": text.strip()}]
            yield submitted, gr.update(interactive=False), pending, gr.update(), gr.update(), event_list, "Waiting for a response..."
            try:
                result = chat_controller.send(session_id, text, history, selected_id)
            except (ChatError, BoardStorageError) as exc:
                error = f"**Chat unavailable:** {exc}"
                yield submitted + [{"role": "assistant", "content": error}], gr.update(value=text, interactive=True), pending, gr.update(), gr.update(), event_list, error
                return
            if result.status == "rejected":
                yield submitted + [{"role": "assistant", "content": result.message}], gr.update(value=text, interactive=True), pending, gr.update(), gr.update(), event_list, result.message
                return
            new_events = event_list
            notice = result.message
            if result.status == "schedule_completed":
                try:
                    new_events = board_store.load_events()
                except BoardStorageError:
                    notice += " Use Refresh to reload the saved board."
            token = result.confirmation_token
            assistant_text = (
                notice
                if result.status == "schedule_completed"
                else display_chat_result(result)
            )
            yield (
                submitted + [{"role": "assistant", "content": assistant_text}],
                gr.update(value="", interactive=True),
                token,
                result.data if token else None,
                gr.update(visible=bool(token)),
                new_events,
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
        today_button.click(
            lambda: datetime.now(planner_controller.timezone).date(),
            outputs=selected_date,
        )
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
            inputs=[canvas_url, canvas_token, events],
            outputs=[
                canvas_table, canvas_status, canvas_token, planner_tasks_table,
                planner_task_snapshot, events, planner_status, planner_tasks_status,
            ],
        )
        import_syllabus_button.click(
            import_syllabus_pdf,
            inputs=[syllabus_file],
            outputs=[syllabus_status, planner_tasks_table, planner_task_snapshot],
        )
        refresh_tasks_button.click(
            reload_planner_tasks,
            outputs=[planner_tasks_table, planner_task_snapshot, planner_tasks_status],
        )
        save_tasks_button.click(
            save_planner_task_details,
            inputs=[planner_tasks_table, planner_task_snapshot],
            outputs=[planner_tasks_table, planner_task_snapshot, planner_tasks_status],
        )
        planner_inputs = [
            plan_start, plan_end, available_days, available_from, available_until,
            daily_limit, minimum_session, maximum_session, preferred_hour,
            sleep_start_hour, sleep_end_hour,
        ]
        save_planner_button.click(
            planner_settings, inputs=planner_inputs, outputs=[planner_status]
        )
        planner_outputs = [
            events, selected_event, details, planner_status, triage_options,
            triage_request, triage_choice, triage_summary, apply_triage_button,
        ]
        generate_schedule_button.click(
            generate_schedule, inputs=[events, *planner_inputs], outputs=planner_outputs
        )
        apply_triage_button.click(
            apply_schedule_option,
            inputs=[triage_choice, triage_options, triage_request, events, *planner_inputs],
            outputs=planner_outputs,
        )
        chat_inputs = [message, chatbot, chat_session, pending_confirmation, selected_event, events]
        chat_outputs = [chatbot, message, pending_confirmation, confirmation_preview, confirmation_group, events, chat_status]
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
