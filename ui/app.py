"""Gradio layout and interactions for the standalone UI prototype."""

from datetime import datetime
from html import escape
import json
from math import isfinite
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
from .calendar_data import move_date
from .calendar_view import date_range_label, render_calendar
from .board_storage import BoardStorageError, BoardStore
from .chat import ChatController, ChatError
from .planner_integration import PlannerIntegration, PlannerIntegrationError
from juggle.canvas_client import CanvasClient, CanvasClientError
from juggle.planner_store import PlannerStorageError


UI_DIR = Path(__file__).parent


def juggle_theme() -> gr.themes.Base:
    """One indigo accent for buttons, focus rings, and calendar highlights."""
    return gr.themes.Soft(
        primary_hue="indigo",
        secondary_hue="sky",
        neutral_hue="slate",
        font=["Inter", "ui-sans-serif", "system-ui", "-apple-system", "Segoe UI", "sans-serif"],
        font_mono=["JetBrains Mono", "ui-monospace", "SFMono-Regular", "Consolas", "monospace"],
    ).set(
        # Plain field labels instead of filled indigo badges.
        block_title_background_fill="none",
        block_title_background_fill_dark="none",
        block_title_text_color="*neutral_500",
        block_title_text_color_dark="*neutral_400",
        block_title_padding="0",
        block_label_background_fill="none",
        block_label_background_fill_dark="none",
        block_label_text_color="*neutral_500",
        block_label_text_color_dark="*neutral_400",
        # Destructive actions read as destructive.
        button_cancel_background_fill="#dc2626",
        button_cancel_background_fill_dark="#b91c1c",
        button_cancel_background_fill_hover="#b91c1c",
        button_cancel_background_fill_hover_dark="#991b1b",
        button_cancel_text_color="white",
        button_cancel_text_color_dark="white",
        button_cancel_text_color_hover="white",
        button_cancel_text_color_hover_dark="white",
    )


def launch_options() -> dict:
    """Theme and stylesheet shared by UI.py and local previews."""
    return {
        "css": (UI_DIR / "app.css").read_text(encoding="utf-8"),
        "theme": juggle_theme(),
    }


def completion_text(event, events=None):
    if not event["completed"]:
        return "Not completed."
    is_class_study = str(event.get("task_id") or "").startswith("class-study:")
    if is_class_study:
        minutes = event.get("actual_minutes")
        return (
            f"Class study session completed · {minutes} minutes recorded."
            if minutes
            else "Class study session completed."
        )
    task_id = event.get("task_id")
    if task_id and events:
        total = sum(
            int(item.get("actual_minutes") or 0)
            for item in events
            if item.get("task_id") == task_id and item["type"] == "Study"
        )
        if total:
            return f"Assignment completed · {total} actual minutes recorded."
    if event["actual_minutes"] is None:
        return "Completed."
    return f"Completed in {event['actual_minutes']} minutes."


def _parse_actual_minutes(value, *, required: bool = False) -> int | None:
    """Parse a free-form minute field so Gradio cannot preempt app validation."""
    if value is None or (isinstance(value, str) and not value.strip()):
        if required:
            raise ValueError("Enter the total actual minutes, or choose Skip.")
        return None
    if isinstance(value, bool):
        raise ValueError("Enter a positive whole number of minutes.")
    try:
        numeric = float(value)
    except (TypeError, ValueError, OverflowError):
        raise ValueError("Enter a positive whole number of minutes.") from None
    if not isfinite(numeric) or not numeric.is_integer() or not 0 < numeric <= 100_000:
        raise ValueError("Enter a positive whole number of minutes, up to 100,000.")
    return int(numeric)


def create_app() -> gr.Blocks:
    board_store = BoardStore()
    planner_controller = PlannerIntegration(board_store)
    chat_controller = ChatController(board_store, planner_controller)

    def load_saved_board():
        events = board_store.load_or_initialize([])
        sample_ids = {"sample-essay", "sample-class", "sample-reading"}
        if any(event["id"] in sample_ids for event in events):
            events, _ = board_store.mutate(
                lambda current: (
                    [event for event in current if event["id"] not in sample_ids],
                    None,
                )
            )
        return events

    today = datetime.now(planner_controller.timezone).date()
    planner_defaults = planner_controller.preference_defaults(today)
    with gr.Blocks(title="Juggle | Semester Planner") as app:
        events = gr.State(value=load_saved_board)
        selected_date = gr.State(today)
        selected_event = gr.State(None)
        completion_task_id = gr.State(None)
        chat_session = gr.State(
            value=lambda: secrets.token_urlsafe(24),
            delete_callback=chat_controller.clear_session,
        )
        pending_confirmation = gr.State(None)
        canvas_items = gr.State([])
        planner_task_snapshot = gr.State(planner_controller.task_snapshot())
        triage_options = gr.State([])
        triage_request = gr.State(None)

        gr.Markdown(
            "# Juggle\nYour week, assignments, and planning assistant.",
            elem_id="juggle-app-header",
        )
        with gr.Row(elem_id="juggle-top-actions"):
            replan_button = gr.Button("Replan Week", variant="primary")
            import_many_button = gr.Button("Import Many")
            open_add_assignment_button = gr.Button("Add Assignment")
            profile_button = gr.Button("👤 Profile", elem_id="profile-settings-button")

        with gr.Row(elem_id="juggle-workspace"):
            with gr.Column(scale=0, min_width=160, elem_id="juggle-sidebar"):
                gr.Markdown("### Workspace")
                nav_calendar = gr.Button("Calendar", elem_id="nav-calendar")
                nav_assignments = gr.Button("Assignments", elem_id="nav-assignments")
                nav_chat = gr.Button("Chat", elem_id="nav-chat")
                nav_imports = gr.Button("Imports", elem_id="nav-imports")
                nav_settings = gr.Button("Settings", elem_id="nav-settings")

            with gr.Column(scale=7, min_width=480, elem_id="main-panel"):
                with gr.Group(elem_classes="calendar-workspace-page") as calendar_page:
                    with gr.Row():
                        gr.Markdown("## ▦ Calendar", scale=2, elem_id="calendar-title")
                        view = gr.Dropdown(
                            ["Day", "Week", "Month"], value="Week",
                            label="View", container=False, filterable=False,
                            allow_custom_value=False, scale=0, min_width=130,
                        )
                    with gr.Row(equal_height=True, elem_id="calendar-toolbar"):
                        today_button = gr.Button(
                            "⌂ Today", size="sm", scale=0, min_width=84,
                            elem_id="calendar-today",
                        )
                        previous = gr.Button("‹", size="sm", scale=0, min_width=42, elem_id="calendar-previous")
                        gr.Markdown(
                            value=date_range_label, inputs=[selected_date, view],
                            scale=3, min_width=180, elem_id="calendar-range",
                        )
                        next_button = gr.Button("›", size="sm", scale=0, min_width=42, elem_id="calendar-next")
                        new_event_button = gr.Button(
                            "＋ New", size="sm", scale=0, min_width=84,
                            elem_id="calendar-new-event",
                        )
                        refresh_button = gr.Button(
                            "↻ Refresh", size="sm", scale=0, min_width=112,
                            elem_id="calendar-refresh",
                        )
                    triage_summary = gr.Markdown(elem_id="triage-summary")
                    triage_choice = gr.Dropdown(
                        choices=[], label="Schedule alternatives when tasks do not fit",
                        interactive=False, visible=False,
                    )
                    apply_triage_button = gr.Button(
                        "Apply selected alternative", variant="primary",
                        interactive=False, visible=False,
                        elem_id="apply-selected-alternative",
                    )
                    calendar = gr.HTML(
                        value=lambda items, day, mode: render_calendar(
                            items,
                            day,
                            mode,
                            now=datetime.now(planner_controller.timezone).replace(tzinfo=None),
                        ),
                        inputs=[events, selected_date, view],
                        css_template=(UI_DIR / "calendar.css").read_text(encoding="utf-8"),
                        js_on_load=(UI_DIR / "calendar.js").read_text(encoding="utf-8"),
                    )
                    status = gr.Markdown(elem_id="calendar-status")
                    with gr.Group(visible=False) as details:
                        gr.Markdown("### Calendar item", elem_id="event-details-title")
                        with gr.Group() as event_edit_controls:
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
                                actual_minutes = gr.Textbox(
                                    label="Actual minutes (optional)",
                                    placeholder="Leave blank if unknown",
                                )
                                save = gr.Button("Save", variant="primary")
                                complete = gr.Button("Mark complete")
                                delete = gr.Button("Delete", variant="stop")
                        with gr.Group(
                            visible=False,
                            elem_classes="assignment-action-card",
                        ) as assignment_action_controls:
                            assignment_action_title = gr.Markdown(
                                elem_classes="assignment-action-title",
                            )
                            assignment_action_description = gr.Markdown(
                                elem_classes="assignment-action-description",
                            )
                            gr.Markdown(
                                "Mark assignment blocks complete together, or finish class study one session at a time."
                            )
                            with gr.Row(equal_height=True):
                                mark_assignment_done_button = gr.Button(
                                    "✓ Mark complete", variant="primary",
                                    visible=False, elem_id="mark-assignment-done",
                                )
                                remove_calendar_assignment_button = gr.Button(
                                    "× Remove", variant="stop",
                                    visible=False, elem_id="remove-calendar-assignment",
                                )
                            with gr.Group(
                                visible=False, elem_classes="remove-assignment-confirm"
                            ) as remove_assignment_confirmation:
                                remove_assignment_confirmation_text = gr.Markdown()
                                with gr.Row():
                                    cancel_remove_assignment_button = gr.Button("Keep assignment")
                                    confirm_remove_assignment_button = gr.Button(
                                        "Remove assignment", variant="stop"
                                    )
                            assignment_action_status = gr.Markdown()
                            with gr.Group(
                                visible=False,
                                elem_classes="completion-feedback",
                            ) as completion_feedback:
                                gr.Markdown("### Help improve future time estimates")
                                gr.Markdown(
                                    "How many minutes did this assignment take in total? Your answer updates your effort calibration."
                                )
                                with gr.Row(equal_height=True):
                                    completion_actual_minutes = gr.Textbox(
                                        label="Total time (minutes)",
                                        placeholder="e.g. 90",
                                        scale=2,
                                        elem_classes="completion-actual-minutes",
                                    )
                                    save_completion_effort_button = gr.Button(
                                        "Save time", variant="primary", scale=1,
                                        elem_id="save-completion-effort",
                                    )
                                    skip_completion_effort_button = gr.Button(
                                        "Skip", scale=1, elem_id="skip-completion-effort",
                                    )
                                completion_feedback_status = gr.Markdown()
                            close_assignment_actions_button = gr.Button(
                                "Close", elem_classes="assignment-modal-close"
                            )

                with gr.Group(visible=False, elem_id="assignments-page") as assignments_page:
                    gr.Markdown("## Assignments")
                    gr.Markdown(
                        "Edit deadlines and estimates here. Juggle uses your saved availability "
                        "to choose study times. Use **Schedule on calendar** to create verified "
                        "study blocks from these assignments."
                    )
                    with gr.Group(elem_id="assignments-table-wrap"):
                        planner_tasks_table = gr.Dataframe(
                            headers=[
                                "Assignment", "Due date", "Due time",
                                "Effort (min)", "Assumed",
                            ],
                            datatype=["str", "str", "str", "number", "str"],
                            value=planner_controller.task_rows(),
                            interactive=True,
                            type="array",
                            label="Saved assignments",
                            # Titles and the assumed-time marker are read-only;
                            # locking them also stops header renames.
                            static_columns=[0, 4],
                            column_widths=["42%", "17%", "13%", "15%", "13%"],
                            wrap=True,
                            max_height=520,
                            buttons=["fullscreen"],
                            elem_id="assignments-table",
                        )
                    gr.Markdown("Dates use YYYY-MM-DD; times use 24-hour HH:MM.")
                    with gr.Row():
                        refresh_tasks_button = gr.Button("Reload assignments")
                        save_tasks_button = gr.Button("Save changes", variant="primary")
                        schedule_assignments_button = gr.Button(
                            "Schedule on calendar", variant="primary"
                        )
                    planner_tasks_status = gr.Markdown()
                    with gr.Accordion("Remove assignments", open=False):
                        remove_assignment_choice = gr.CheckboxGroup(
                            choices=planner_controller.task_choices(),
                            label="Select assignments to remove",
                            value=[],
                        )
                        remove_assignment_button = gr.Button(
                            "Remove selected assignments", variant="stop"
                        )
                        gr.Markdown(
                            "Their study blocks will be removed and remaining work replanned once."
                        )
                        with gr.Row():
                            remove_all_confirm = gr.Checkbox(
                                label="I understand this removes all saved assignments and their study blocks",
                                value=False,
                                scale=3,
                            )
                            remove_all_button = gr.Button(
                                "Remove all", variant="stop", scale=1
                            )

                with gr.Group(visible=False, elem_id="imports-page") as imports_page:
                    gr.Markdown("## Imports")
                    gr.Markdown(
                        "Import assignments from Canvas or a syllabus file using **Import Many** above. "
                        "Canvas access tokens are used for the request only and are not stored."
                    )
                    open_imports_button = gr.Button("Open Import Many", variant="primary")

                with gr.Group(visible=False, elem_id="settings-page") as settings_page:
                    gr.Markdown("## Profile and planning settings")
                    gr.Markdown(
                        "Set when you can study and your daily limits. The planner uses these "
                        "preferences to build a schedule."
                    )
                    with gr.Row(equal_height=True, elem_id="profile-settings-row"):
                        with gr.Column(elem_id="profile-availability-card"):
                            gr.Markdown("### Planning window and availability")
                            with gr.Row():
                                plan_start = gr.Textbox(
                                    label="Start date (YYYY-MM-DD)", value=planner_defaults[0]
                                )
                                plan_end = gr.Textbox(
                                    label="End date (YYYY-MM-DD)", value=planner_defaults[1]
                                )
                            available_days = gr.CheckboxGroup(
                                choices=["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"],
                                value=planner_defaults[2], label="Days available",
                            )
                            with gr.Row():
                                available_from = gr.Textbox(
                                    label="Study from (HH:MM)", value=planner_defaults[3]
                                )
                                available_until = gr.Textbox(
                                    label="Study until (HH:MM)", value=planner_defaults[4]
                                )

                        with gr.Column(elem_id="profile-preferences-card"):
                            gr.Markdown("### Study preferences")
                            with gr.Row():
                                daily_limit = gr.Number(
                                    label="Daily limit (minutes)", value=planner_defaults[5], precision=0
                                )
                                minimum_session = gr.Number(
                                    label="Shortest session (minutes)", value=planner_defaults[6], precision=0
                                )
                                maximum_session = gr.Number(
                                    label="Longest session (minutes)", value=planner_defaults[7], precision=0
                                )
                            with gr.Row():
                                preferred_hour = gr.Dropdown(
                                    choices=list(range(24)), value=planner_defaults[8],
                                    label="Preferred start hour (soft preference)"
                                )
                                sleep_start_hour = gr.Dropdown(
                                    choices=list(range(24)), value=planner_defaults[9],
                                    label="Sleep starts"
                                )
                                sleep_end_hour = gr.Dropdown(
                                    choices=list(range(24)), value=planner_defaults[10],
                                    label="Sleep ends"
                                )
                            gr.Markdown(
                                "The preferred hour is a soft target: sessions start near it when "
                                "deadlines, sleep, and availability allow. To block a specific time "
                                "(a class, a shift), use **＋ New** on Calendar and choose "
                                "**Commitment**."
                            )
                            save_planner_button = gr.Button(
                                "Save and replan", variant="primary"
                            )
                            planner_status = gr.Markdown()

                    with gr.Column(elem_id="class-study-settings-card"):
                        gr.Markdown("### Class study time")
                        gr.Markdown(
                            "Add a separate study-time target for each class and choose how often it repeats. "
                            "These sessions are scheduled independently from assignment work; "
                            "assignment estimates stay in Assignments. Daily targets repeat on "
                            "days you have availability; one-time targets are scheduled once "
                            "in the planning window."
                        )
                        class_study_recurrence = gr.Dropdown(
                            choices=["Weekly", "Daily", "One-time"],
                            value=planner_controller.class_study_recurrence(),
                            label="Repeat class study time",
                            filterable=False,
                            allow_custom_value=False,
                        )
                        class_study_table = gr.Dataframe(
                            headers=["Class", "Study minutes per recurrence"],
                            datatype=["str", "number"],
                            value=planner_controller.class_study_rows(),
                            interactive=True,
                            type="array",
                            row_count=1,
                            column_count=2,
                            column_widths=["60%", "40%"],
                            wrap=True,
                            buttons=[],
                            label="Class study targets",
                            elem_id="class-study-table",
                        )
                        save_class_study_button = gr.Button(
                            "Save class study targets", variant="primary"
                        )
                        class_study_status = gr.Markdown()

                    with gr.Group(elem_id="canvas-connection-card"):
                        gr.Markdown("### ◉ Canvas connection", elem_id="canvas-connection-heading")
                        gr.Markdown(
                            "Save your school's Canvas site once. Import Many asks for your "
                            "access token for each import; it is used for that request only.",
                            elem_id="canvas-connection-description",
                        )
                        with gr.Row(elem_id="canvas-site-row", equal_height=True):
                            canvas_url_input = gr.Textbox(
                                label="Canvas site address",
                                value=planner_controller.canvas_base_url(),
                                placeholder="https://canvas.yourschool.edu",
                                scale=4,
                            )
                            save_canvas_site_button = gr.Button(
                                "Save site", scale=1, min_width=130,
                                elem_id="canvas-save-site",
                            )
                        canvas_site_status = gr.Markdown(elem_id="canvas-site-status")

                with gr.Group(visible=False, elem_id="chat-page") as chat_page:
                    gr.Markdown("## Plan with Juggle", elem_id="chat-page-title")
                    gr.Markdown(
                        "Use the assistant panel on the right for schedule changes and questions "
                        "about Juggle. Select an assignment on Calendar first to give chat its context.",
                        elem_id="chat-page-intro",
                    )
                    with gr.Row(elem_id="chat-command-buttons"):
                        chat_add_button = gr.Button(
                            "+  Add assignment", elem_id="chat-command-add"
                        )
                        chat_replan_button = gr.Button(
                            "↻  Replan week", elem_id="chat-command-replan"
                        )
                        chat_move_button = gr.Button(
                            "→  Move selected assignment", elem_id="chat-command-move"
                        )
                    gr.Markdown(
                        "These buttons start a request in the chat box. Add any missing details, then press Send. "
                        "For example: `add HW10 due Friday` or `I'm busy from 11:00 to 13:00`.",
                        elem_id="chat-command-help",
                    )
                    gr.Markdown(
                        "Juggle helps with planning and app navigation. It won’t answer unrelated questions or do assignment work.",
                        elem_id="chat-page-scope",
                    )

            with gr.Column(scale=3, min_width=330, elem_id="chat-panel"):
                gr.Markdown("## ✦ Juggle AI", elem_id="chat-heading")
                gr.Markdown(
                    "I can help you use Juggle and manage assignments or schedules. "
                    "I can’t answer unrelated questions or solve assignment content."
                )
                gr.Markdown(
                    "Try: `add HW10 due Friday` · `replan` · `mark HW10 done` · `where are imports?`"
                )
                with gr.Row(elem_id="chat-selected-item-row"):
                    selected_item_context = gr.Markdown(
                        "No calendar item selected. Select an assignment to discuss it here.",
                        scale=4, elem_id="chat-selected-item",
                    )
                    clear_selected_button = gr.Button(
                        "Clear selection", scale=0, min_width=128,
                        elem_id="clear-selected-item",
                    )
                chatbot = gr.Chatbot(
                    label="Conversation", height=480, elem_id="juggle-chat-history"
                )
                message = gr.Textbox(
                    label="Message", placeholder="Ask about an assignment or your schedule",
                    elem_id="juggle-chat-input",
                )
                send = gr.Button("Send", variant="primary", elem_id="juggle-chat-send")
                chat_status = gr.Markdown()
                with gr.Accordion("Commands and privacy", open=False):
                    gr.Markdown(
                        "- `add HW10 due Friday` — add a deadline and schedule study time\n"
                        "- `replan` — rebuild the schedule\n"
                        "- `reset the scheduler` — regenerate it from saved assignments and availability\n"
                        "- `mark HW10 done` — complete its study blocks\n"
                        "- `remove all assignments` — review and confirm bulk removal\n"
                        "- `remove all classes` — review and confirm class events to remove\n"
                        "- `remove busy time 11:00-13:00` — remove a saved busy block\n"
                        "- `remove work from 16:00-19:00` — remove a named commitment\n"
                        "- `where do I set availability?` — find a Juggle setting\n"
                        "- `how do I import a syllabus?` — get UI help\n\n"
                        "Chat text and recent schedule details go to OpenAI; Canvas tokens stay local."
                    )
                with gr.Group(visible=False) as confirmation_group:
                    gr.Markdown("Review the proposed change:")
                    confirmation_preview = gr.Textbox(
                        label="What will happen", lines=5, interactive=False
                    )
                    with gr.Row():
                        confirm_button = gr.Button("Confirm", variant="primary")
                        cancel_button = gr.Button("Cancel")

        with gr.Group(visible=False, elem_id="assignment-modal") as assignment_modal:
            gr.Markdown("## Add an assignment")
            gr.Markdown(
                "Add it to Assignments with its deadline. Juggle chooses study times from your "
                "saved availability and places verified study blocks on Calendar."
            )
            with gr.Row():
                assignment_title_input = gr.Textbox(
                    label="Assignment", placeholder="e.g. CSCI470 project report", scale=3
                )
                assignment_due_date_input = gr.Textbox(
                    label="Due date", placeholder="YYYY-MM-DD", scale=2
                )
            with gr.Row():
                assignment_due_time_input = gr.Textbox(
                    label="Due time (optional)", placeholder="HH:MM; defaults to 23:59", scale=2
                )
                assignment_effort_input = gr.Textbox(
                    label="Effort in minutes (optional; defaults to 90)",
                    placeholder="e.g. 90",
                    scale=2,
                )
            assignment_add_status = gr.Markdown()
            with gr.Row():
                add_assignment_button = gr.Button("Add and schedule", variant="primary")
                close_assignment_modal = gr.Button("Cancel")

        with gr.Group(visible=False, elem_id="import-modal") as import_modal:
            gr.Markdown("## Import many assignments")
            gr.Markdown(
                "Choose Canvas or a syllabus file. Imported tasks appear in **Assignments**. "
                "The Canvas site is saved in Profile settings; the token is cleared after loading."
            )
            with gr.Row(equal_height=True, elem_id="import-options-row"):
                with gr.Column(scale=3, min_width=460, elem_id="canvas-import-card"):
                    gr.Markdown("### Canvas To-do")
                    gr.Markdown(
                        "Load tasks, review due dates and effort, then import them. "
                        "Edit due dates and effort; Canvas titles stay fixed. Course IDs and item "
                        "types match Canvas records and group effort estimates; they stay local "
                        "and are never sent to chat."
                    )
                    canvas_token = gr.Textbox(
                        label="Canvas access token", placeholder="Paste your own token", type="password"
                    )
                    load_canvas_button = gr.Button("Load Canvas tasks", variant="primary")
                    canvas_status = gr.Markdown()
                    canvas_table = gr.Dataframe(
                        headers=["Assignment", "Due date/time", "Effort (min)"],
                        datatype=["str", "str", "number"],
                        value=[], interactive=True, type="array",
                        label="Review assignments before importing",
                        static_columns=[0],
                        column_widths=["52%", "28%", "20%"],
                        wrap=True,
                        max_height=420,
                        buttons=["fullscreen"],
                        elem_id="canvas-table",
                    )
                    import_canvas_button = gr.Button("Import assignments", variant="primary")
                    canvas_import_status = gr.Markdown()
                with gr.Column(scale=2, min_width=350, elem_id="syllabus-import-card"):
                    gr.Markdown("### Syllabus file")
                    gr.Markdown(
                        "Extract assignment names, deadlines, and estimates from a course document."
                    )
                    syllabus_file = gr.File(
                        label="PDF, DOCX, TXT, or Markdown · max 10 MB",
                        file_types=[".pdf", ".docx", ".txt", ".md"], type="filepath",
                    )
                    import_syllabus_button = gr.Button("Extract assignments", variant="primary")
                    syllabus_status = gr.Markdown()
            with gr.Row():
                close_import_modal = gr.Button("Close")

        canvas_url = gr.State(planner_controller.canvas_base_url())
        detail_outputs = [
            selected_event, details, event_edit_controls, assignment_action_controls,
            assignment_action_title, assignment_action_description,
            title, start, end, event_type,
            actual_minutes, completion, delete, complete,
            mark_assignment_done_button, remove_calendar_assignment_button,
            assignment_action_status, status,
        ]

        def assignment_detail_markdown(event):
            task_id = event.get("task_id")
            if not task_id:
                return ""
            try:
                saved = planner_controller.planner_store.load_inputs(
                    planner_controller.profile_id
                )
            except PlannerStorageError:
                return "Assignment details could not be loaded."
            task = next(
                (item for item in saved.tasks if item.task_id == task_id),
                None,
            )
            if task is None:
                return "No additional assignment details were saved."

            due_at = task.due_at
            if due_at.tzinfo is not None:
                due_at = due_at.astimezone(planner_controller.timezone)
            due_text = due_at.strftime("%a %b %d, %I:%M %p")
            if task.due_time_assumed:
                due_text += " (assumed)"
            lines = [f"**Due:** {due_text}"]
            if task.course_name:
                lines.append(f"**Course:** {escape(task.course_name)}")
            lines.append(f"**Estimated effort:** {task.effort_minutes} minutes")
            if task.grade_weight is not None:
                lines.append(f"**Grade weight:** {task.grade_weight:g}% of course grade")

            evidence = next(
                (item for item in saved.source_evidence if item.task_id == task_id),
                None,
            )
            if evidence:
                source_label = escape(evidence.source_kind.replace("_", " ").title())
                if evidence.page_number is not None:
                    source_label += f", page {evidence.page_number}"
                lines.extend([
                    f"**Description / source excerpt ({source_label}):**",
                    f"> {escape(evidence.quote)}",
                ])
            else:
                lines.append("**Description:** No additional description was provided.")
            return "\n\n".join(lines)

        def show_event(event, event_list=None, action_message=""):
            task_id = event.get("task_id")
            is_class_study = str(task_id or "").startswith("class-study:")
            task_blocks = [
                item for item in (event_list or [event])
                if item.get("task_id") == task_id and item["type"] == "Study"
            ] if task_id else []
            assignment_pending = any(not item["completed"] for item in task_blocks)
            displayed_title = event["title"]
            if is_class_study and displayed_title.startswith("Class study: "):
                displayed_title = displayed_title[len("Class study: "):]
            action_title = (
                f"### Class study session: {escape(displayed_title)}"
                if is_class_study
                else f"### {escape(event['title'])}"
            )
            mark_label = (
                ("✓ Session completed" if event["completed"] else "✓ Mark this session done")
                if is_class_study
                else ("✓ Mark complete" if assignment_pending else "✓ Completed")
            )
            return (
                event["id"], gr.update(visible=True),
                gr.update(visible=not task_id), gr.update(visible=bool(task_id)),
                action_title,
                assignment_detail_markdown(event),
                event["title"],
                event["start"].replace("T", " "), event["end"].replace("T", " "),
                event["type"],
                str(event["actual_minutes"]) if event["actual_minutes"] is not None else "",
                completion_text(event, event_list),
                gr.update(visible=not task_id),
                gr.update(
                    visible=event["type"] == "Study"
                    and not event["completed"] and not task_id
                ),
                gr.update(
                    value=mark_label,
                    visible=bool(task_id),
                    interactive=bool(task_id) and (
                        not event["completed"] if is_class_study else assignment_pending
                    ),
                ),
                gr.update(visible=bool(task_id) and not is_class_study),
                action_message or (
                    "Already marked complete." if task_id and not assignment_pending else ""
                ),
                "",
            )

        def add_assignment_from_form(name, due_date, due_time, effort_minutes):
            try:
                try:
                    due_date = datetime.strptime(
                        str(due_date or "").strip(), "%Y-%m-%d"
                    ).date()
                except ValueError:
                    raise PlannerIntegrationError(
                        "Enter the deadline date as YYYY-MM-DD."
                    ) from None
                raw_time = str(due_time or "").strip()
                time_assumed = not raw_time
                try:
                    due_clock = datetime.strptime(
                        raw_time or "23:59", "%H:%M"
                    ).time()
                except ValueError:
                    raise PlannerIntegrationError(
                        "Enter the deadline time as 24-hour HH:MM, such as 20:30."
                    ) from None
                due_at = datetime.combine(due_date, due_clock).strftime("%Y-%m-%d %H:%M")
                raw_effort = (
                    "" if effort_minutes is None else str(effort_minutes).strip()
                )
                if raw_effort:
                    try:
                        numeric_effort = float(raw_effort)
                    except (TypeError, ValueError, OverflowError):
                        raise PlannerIntegrationError(
                            "Effort must be a positive whole number of minutes, up to 10,000."
                        ) from None
                    if (
                        not isfinite(numeric_effort)
                        or not numeric_effort.is_integer()
                        or not 0 < numeric_effort <= 10_000
                    ):
                        raise PlannerIntegrationError(
                            "Effort must be a positive whole number of minutes, up to 10,000."
                        )
                    effort_value = int(numeric_effort)
                else:
                    effort_value = 90
                result = planner_controller.add_assignment_and_replan(
                    title=name,
                    due_at=due_at,
                    effort_minutes=effort_value,
                    due_time_assumed=time_assumed,
                )
                updated_events = board_store.load_events()
                if result.get("triage") and result.get("options"):
                    rows = result["options"]
                    labels = [row["label"] for row in rows]
                    triage_ui = (
                        rows,
                        {"_saved_profile_request": result.get("request")},
                        gr.update(
                            choices=labels, value=labels[0] if labels else None,
                            interactive=bool(labels), visible=bool(labels),
                        ),
                        result.get("summary", ""),
                        gr.update(interactive=bool(labels), visible=bool(labels)),
                    )
                    page = "calendar"
                    message = (
                        "Assignment saved in Assignments. The current calendar was left "
                        "unchanged; verified alternatives are shown above the calendar. "
                        + result["message"]
                    )
                else:
                    triage_ui = (
                        [], None,
                        gr.update(choices=[], value=None, interactive=False, visible=False),
                        "", gr.update(interactive=False, visible=False),
                    )
                    page = "calendar" if result["saved"] else "assignments"
                    message = (
                        "Assignment is in Assignments and scheduled on Calendar. "
                        if result["saved"]
                        else "Assignment is in Assignments, but Calendar was not updated. "
                    ) + result["message"]
                return (
                    "", "", "", "",
                    planner_controller.task_rows(),
                    planner_controller.task_snapshot(),
                    gr.update(choices=planner_controller.task_choices(), value=[]),
                    updated_events,
                    message,
                    message,
                    message,
                    gr.update(visible=False),
                    *triage_ui,
                    *navigate(page),
                )
            except (PlannerIntegrationError, PlannerStorageError, BoardStorageError, ValueError) as exc:
                return (
                    gr.update(), gr.update(), gr.update(), gr.update(),
                    gr.update(), gr.update(), gr.update(), gr.update(),
                    f"**Assignment was not added:** {escape(str(exc))}",
                    gr.update(), gr.update(), gr.update(),
                    *(gr.update() for _ in range(5)),
                    *(gr.update() for _ in page_groups),
                )
            except Exception:
                return (
                    gr.update(), gr.update(), gr.update(), gr.update(),
                    gr.update(), gr.update(), gr.update(), gr.update(),
                    "**Assignment was not added:** unexpected error.",
                    gr.update(), gr.update(), gr.update(),
                    *(gr.update() for _ in range(5)),
                    *(gr.update() for _ in page_groups),
                )

        def save_details(event_list, event_id, name, start_text, end_text, kind):
            try:
                if event_id is None:
                    updated, saved_id = board_store.mutate(
                        lambda current: board_add(
                            current, name, start_text, end_text, kind
                        ),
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
            message = "Event saved to the local board."
            if saved["type"] == "Commitment":
                overlaps = [
                    item for item in updated
                    if item["type"] == "Study" and not item["completed"]
                    and item.get("task_id")
                    and item["start"] < saved["end"] and item["end"] > saved["start"]
                ]
                if overlaps:
                    message = (
                        f"Commitment saved. It overlaps {len(overlaps)} study block(s); "
                        "press **Replan Week** to move them around it."
                    )
            return (
                updated, *show_event(saved, updated)[:-1],
                message,
            )

        def open_new_event(day):
            start_text = f"{day.isoformat()} 09:00"
            end_text = f"{day.isoformat()} 10:00"
            return (
                None, gr.update(visible=True), gr.update(visible=True),
                gr.update(visible=False), "", "",
                "", start_text, end_text, "Commitment", "", "",
                gr.update(visible=False), gr.update(visible=False),
                gr.update(visible=False), gr.update(visible=False), "",
                "New calendar item: use **Commitment** for classes, shifts, or other busy "
                "time the planner must avoid. Fill in the details and press **Save**.",
            )

        def delete_event(event_list, event_id):
            try:
                expected = get_event(event_list, event_id)
                if expected["type"] == "Commitment":
                    current = board_store.load_events()
                    if get_event(current, event_id) != expected:
                        raise ValueError(
                            "The calendar item changed. Refresh and try again."
                        )
                    result = planner_controller.remove_commitment(event_id)
                    updated = board_store.load_events()
                    message = result["message"]
                else:
                    updated, _ = board_store.mutate(
                        lambda current: (board_delete(current, event_id), None), expected
                    )
                    message = "Event removed from the local board."
            except (
                ValueError, BoardStorageError, PlannerStorageError,
                PlannerIntegrationError,
            ) as exc:
                return event_list, event_id, gr.update(), f"**Could not delete:** {exc}"
            return (
                updated, None, gr.update(visible=False),
                message,
            )

        def mark_complete(event_list, event_id, minutes):
            try:
                actual_minutes_value = _parse_actual_minutes(minutes)
                expected = get_event(event_list, event_id)
                updated, _ = board_store.mutate(
                    lambda current: (
                        board_mark_done(current, event_id, actual_minutes_value), None
                    ),
                    expected,
                )
            except (ValueError, BoardStorageError) as exc:
                return event_list, gr.update(), gr.update(), f"**Could not complete:** {exc}"
            completed_event = get_event(updated, event_id)
            task_id = completed_event.get("task_id")
            task_pending = any(
                item.get("task_id") == task_id
                and item["type"] == "Study"
                and not item["completed"]
                for item in updated
            ) if task_id else False
            return (
                updated, completion_text(completed_event),
                gr.update(visible=bool(task_id and task_pending)),
                "Completion saved to the local board.",
            )

        def mark_selected_assignment_done(event_list, event_id):
            try:
                selected = get_event(event_list, event_id)
                task_id = selected.get("task_id")
                if not task_id:
                    raise ValueError("This calendar item is not linked to an assignment.")

                if task_id.startswith("class-study:"):
                    if selected["completed"]:
                        return (
                            event_list, *show_event(selected, event_list)[:-1],
                            "This class study session is already complete.",
                        )
                    session_minutes = int(
                        (
                            datetime.fromisoformat(selected["end"])
                            - datetime.fromisoformat(selected["start"])
                        ).total_seconds()
                        // 60
                    )
                    updated, _ = board_store.mutate(
                        lambda current: (
                            board_mark_done(
                                current,
                                event_id,
                                selected.get("actual_minutes") or session_minutes,
                            ),
                            None,
                        ),
                        selected,
                    )
                    selected_after = get_event(updated, event_id)
                    return (
                        updated, *show_event(selected_after, updated)[:-1],
                        "Class study session marked complete.",
                    )

                def complete_assignment(current):
                    linked = [
                        item for item in current
                        if item.get("task_id") == task_id and item["type"] == "Study"
                    ]
                    if not linked:
                        raise ValueError("No scheduled study blocks were found for this assignment.")
                    updated = current
                    count = 0
                    for item in linked:
                        if not item["completed"]:
                            updated = board_mark_done(
                                updated, item["id"], item["actual_minutes"]
                            )
                            count += 1
                    return updated, count

                updated, count = board_store.mutate(complete_assignment, selected)
                selected_after = get_event(updated, event_id)
                note = (
                    "Assignment marked done across all scheduled study blocks."
                    if count
                    else "This assignment was already marked done."
                )
                return (
                    updated, *show_event(selected_after, updated)[:-1], note,
                )
            except (ValueError, BoardStorageError) as exc:
                return (
                    event_list, event_id, gr.update(),
                    *(gr.update() for _ in detail_outputs[2:-1]),
                    f"**Could not mark assignment done:** {escape(str(exc))}",
                )
            except Exception:
                return (
                    event_list, event_id, gr.update(),
                    *(gr.update() for _ in detail_outputs[2:-1]),
                    "**Could not mark assignment done:** unexpected error.",
                )

        def sync_completion_feedback(event_list, event_id):
            if not event_id:
                return gr.update(visible=False), None, None, ""
            try:
                selected = get_event(event_list, event_id)
            except ValueError:
                return gr.update(visible=False), None, None, ""
            task_id = selected.get("task_id")
            if str(task_id or "").startswith("class-study:"):
                return gr.update(visible=False), None, None, ""
            linked = [
                item for item in (event_list or [])
                if item.get("task_id") == task_id and item["type"] == "Study"
            ] if task_id else []
            needs_feedback = bool(linked) and all(
                item["completed"] for item in linked
            ) and not any(item.get("actual_minutes") for item in linked)
            if not needs_feedback:
                return gr.update(visible=False), None, None, ""
            return (
                gr.update(visible=True),
                task_id,
                None,
                f"How many minutes did **{escape(selected['title'])}** take in total?",
            )

        def save_assignment_effort(event_list, task_id, event_id, minutes):
            try:
                numeric = _parse_actual_minutes(minutes, required=True)
                board_store.save_assignment_effort(task_id, numeric)
                updated = board_store.load_events()
                selected = next((item for item in updated if item["id"] == event_id), None)
                if selected is None:
                    selected = next(
                        item for item in updated if item.get("task_id") == task_id
                    )
                note = (
                    f"Saved {numeric} actual minutes. Juggle will use this to improve "
                    "future effort estimates."
                )
                detail_values = show_event(selected, updated, note)
                return (
                    updated, *detail_values,
                    gr.update(visible=False), None, None, note,
                )
            except (ValueError, BoardStorageError, StopIteration) as exc:
                return (
                    event_list, *(gr.update() for _ in detail_outputs),
                    gr.update(visible=True), task_id, gr.update(), escape(str(exc)),
                )
            except Exception:
                return (
                    event_list, *(gr.update() for _ in detail_outputs),
                    gr.update(visible=True), task_id, gr.update(),
                    "Could not save actual time. Try again.",
                )

        def skip_assignment_effort():
            return (
                gr.update(visible=False), None, None,
                "Skipped. Select this completed assignment later to add actual time.",
                "Actual time skipped. Select the completed assignment later to log it.",
            )

        def selected_item_context_text(event_list, event_id):
            if not event_id:
                return "No calendar item selected. Select an assignment to discuss it here."
            try:
                event = get_event(event_list, event_id)
            except ValueError:
                return "That calendar item is no longer available. Select another item."
            task_id = str(event.get("task_id") or "")
            kind = (
                "class study session" if task_id.startswith("class-study:")
                else "assignment" if task_id else "calendar item"
            )
            guidance = (
                "Ask Juggle about this class's weekly study target or schedule."
                if task_id.startswith("class-study:")
                else "Ask Juggle about its schedule, deadline, estimate, or status."
            )
            return (
                f"**Selected {kind}: {escape(event['title'])}** · "
                f"{event['start'].replace('T', ' ')}–{event['end'].replace('T', ' ')}. "
                + guidance
            )

        def refresh_schedule(event_list):
            try:
                updated = board_store.load_events()
            except BoardStorageError as exc:
                return event_list, gr.update(), gr.update(), f"**Could not refresh:** {exc}"
            return updated, None, gr.update(visible=False), "Schedule refreshed."

        def load_canvas_todo(base_url, access_token):
            try:
                tasks = planner_controller.fetch_canvas_todo(base_url, access_token)
            except CanvasClientError as exc:
                return (
                    [], f"**Canvas could not be loaded:** {escape(str(exc))}",
                    gr.update(value=""), [],
                )
            except Exception:
                return (
                    [],
                    "**Canvas could not be loaded:** unexpected error. Check the saved site and try again.",
                    gr.update(value=""), [],
                )
            if not tasks:
                return (
                    [],
                    "No Canvas To-do assignments currently need submission.",
                    gr.update(value=""),
                    [],
                )
            all_rows = planner_controller.canvas_rows(tasks)
            display_rows = [[row[2], row[3], row[4]] for row in all_rows]
            undated = sum(1 for task in tasks if task.due_at is None)
            undated_note = (
                f" {undated} item(s) have no Canvas due date: enter its due date "
                "as YYYY-MM-DD HH:MM before importing."
                if undated else ""
            )
            return (
                display_rows,
                f"Loaded {len(tasks)} Canvas items. Review the assignment, due date, and effort, "
                "then click Import assignments. Course and item IDs remain local for matching."
                + undated_note,
                gr.update(value=""),
                tasks,
            )

        def import_canvas_assignments(items, rows, event_list):
            try:
                if not items:
                    raise PlannerIntegrationError("Load Canvas To-do items first.")
                table = rows.tolist() if hasattr(rows, "tolist") else rows
                if not isinstance(table, list) or len(table) != len(items):
                    raise PlannerIntegrationError("Canvas rows changed. Load To-do items again.")
                source_rows = []
                for task, row in zip(items, table):
                    if hasattr(row, "tolist"):
                        row = row.tolist()
                    if not isinstance(row, (list, tuple)) or len(row) < 3:
                        raise PlannerIntegrationError(
                            "Each row needs an assignment, due date, and effort estimate."
                        )
                    if str(row[0]) != task.title:
                        raise PlannerIntegrationError(
                            "Canvas assignment names are read-only. Reload the Canvas list to restore them."
                        )
                    source_rows.append([
                        task.source_course_id,
                        task.kind.title(),
                        task.title,
                        row[1],
                        row[2],
                    ])
                count, pending, schedule = planner_controller.import_canvas_and_replan(
                    items, source_rows
                )
                new_events = event_list
                if schedule["saved"]:
                    try:
                        new_events = board_store.load_events()
                    except BoardStorageError:
                        schedule["message"] += " Use Refresh to reload the saved board."
                note = f"Imported {count} Canvas assignments. {schedule['message']}"
                if pending:
                    note += "\n\nItems needing a due date were skipped:\n" + "\n".join(
                        f"- {escape(item)}" for item in pending
                    )
                assignment_note = (
                    f"Saved {count} Canvas assignments. They are listed below. "
                    + schedule["message"]
                    if count
                    else "No Canvas assignments were added. Review the import status and due dates."
                )
                if pending:
                    assignment_note += "\n\nItems needing a due date or estimate:\n" + "\n".join(
                        f"- {escape(item)}" for item in pending
                    )
                return (
                    note, planner_controller.task_rows(), planner_controller.task_snapshot(),
                    new_events, schedule["message"],
                    assignment_note,
                    gr.update(choices=planner_controller.task_choices(), value=[]),
                    gr.update(visible=False) if count else gr.update(visible=True),
                    *navigate("assignments" if count else "imports"),
                )
            except (PlannerIntegrationError, PlannerStorageError, ValueError) as exc:
                message = f"**Canvas assignments were not imported:** {escape(str(exc))}"
                return (
                    message, gr.update(), gr.update(), event_list, gr.update(), message,
                    gr.update(), gr.update(), *(gr.update() for _ in page_groups),
                )
            except Exception:
                message = "**Canvas assignments were not imported:** unexpected error."
                return (
                    message, gr.update(), gr.update(), event_list, gr.update(), message,
                    gr.update(), gr.update(), *(gr.update() for _ in page_groups),
                )

        def reload_planner_tasks():
            try:
                rows = planner_controller.task_rows()
                return (
                    rows,
                    planner_controller.task_snapshot(),
                    f"Loaded {len(rows)} saved assignments.",
                    gr.update(choices=planner_controller.task_choices(), value=[]),
                )
            except Exception:
                return [], [], "**Could not load saved assignments.**", gr.update()

        def sync_saved_task_controls():
            try:
                return (
                    planner_controller.task_rows(),
                    planner_controller.task_snapshot(),
                    gr.update(choices=planner_controller.task_choices(), value=[]),
                )
            except Exception:
                return gr.update(), gr.update(), gr.update()

        def save_planner_task_details(rows, snapshot):
            try:
                count = planner_controller.save_task_rows(rows, snapshot)
                return (
                    planner_controller.task_rows(),
                    planner_controller.task_snapshot(),
                    f"Saved due dates, times, and effort for {count} assignments.",
                    gr.update(choices=planner_controller.task_choices(), value=[]),
                )
            except (PlannerIntegrationError, PlannerStorageError, ValueError) as exc:
                return rows, snapshot, f"**Assignment details were not saved:** {escape(str(exc))}", gr.update()
            except Exception:
                return rows, snapshot, "**Assignment details were not saved:** unexpected error.", gr.update()

        def assignment_remove_result(
            planner_rows, snapshot, choice_update, event_list, event_id,
            details_update, planner_message, done_update, remove_update,
            detail_message, main_message,
        ):
            return (
                planner_rows, snapshot, choice_update, event_list, event_id,
                details_update, planner_message, done_update, remove_update,
                detail_message, main_message,
            )

        def remove_saved_assignment(task_ids, event_list, selected_event_id):
            task_ids = [task_ids] if isinstance(task_ids, str) else task_ids
            if not task_ids:
                return assignment_remove_result(
                    gr.update(), gr.update(), gr.update(), event_list,
                    selected_event_id, gr.update(), "Select one or more assignments to remove.",
                    gr.update(), gr.update(), gr.update(),
                    "Select one or more assignments to remove.",
                )
            try:
                result = planner_controller.remove_assignments(task_ids)
            except (PlannerIntegrationError, PlannerStorageError, BoardStorageError, ValueError) as exc:
                message = f"**Assignment was not removed:** {escape(str(exc))}"
                return assignment_remove_result(
                    gr.update(), gr.update(), gr.update(), event_list,
                    selected_event_id, gr.update(), message,
                    gr.update(), gr.update(), gr.update(), message,
                )
            except Exception:
                message = "**Assignment was not removed:** unexpected error."
                return assignment_remove_result(
                    gr.update(), gr.update(), gr.update(), event_list,
                    selected_event_id, gr.update(), message,
                    gr.update(), gr.update(), gr.update(), message,
                )
            try:
                updated_events = board_store.load_events()
                updated_rows = planner_controller.task_rows()
                updated_snapshot = planner_controller.task_snapshot()
                updated_choices = planner_controller.task_choices()
                selected_after = next(
                    (item for item in updated_events if item["id"] == selected_event_id),
                    None,
                )
                selected_task_id = selected_after.get("task_id") if selected_after else None
                task_pending = bool(selected_task_id) and any(
                    item.get("task_id") == selected_task_id
                    and item["type"] == "Study"
                    and not item["completed"]
                    for item in updated_events
                )
                details_update = gr.update(visible=selected_after is not None)
                selected_update = selected_after["id"] if selected_after else None
                done_update = gr.update(
                    value="✓ Mark complete" if task_pending else "✓ Completed",
                    visible=bool(selected_task_id),
                    interactive=bool(selected_task_id),
                )
                remove_update = gr.update(visible=bool(selected_task_id))
                return assignment_remove_result(
                    updated_rows,
                    updated_snapshot,
                    gr.update(choices=updated_choices, value=[]),
                    updated_events,
                    selected_update,
                    details_update,
                    result["message"],
                    done_update,
                    remove_update,
                    "",
                    result["message"],
                )
            except Exception:
                message = result["message"] + " Refresh saved assignments and the board to reload the view."
                return assignment_remove_result(
                    gr.update(), gr.update(), gr.update(), event_list,
                    selected_event_id, gr.update(), message,
                    gr.update(), gr.update(), gr.update(), message,
                )

        def remove_all_assignments(confirmed, event_list, selected_event_id):
            if not confirmed:
                return (
                    *(gr.update() for _ in range(6)),
                    "Confirm removal using the checkbox first.",
                    *(gr.update() for _ in range(4)),
                    gr.update(value=False),
                )
            task_ids = [task_id for _, task_id in planner_controller.task_choices()]
            if not task_ids:
                return (
                    *(gr.update() for _ in range(6)),
                    "There are no saved assignments to remove.",
                    *(gr.update() for _ in range(4)),
                    gr.update(value=False),
                )
            result = remove_saved_assignment(task_ids, event_list, selected_event_id)
            return (*result, gr.update(value=False))

        def remove_calendar_assignment(event_list, event_id):
            try:
                selected = get_event(event_list, event_id)
            except ValueError as exc:
                return remove_saved_assignment([], event_list, event_id)
            task_id = selected.get("task_id")
            if not task_id:
                return remove_saved_assignment([], event_list, event_id)
            return remove_saved_assignment([task_id], event_list, event_id)

        def request_remove_calendar_assignment(event_list, event_id):
            try:
                selected = get_event(event_list, event_id)
            except ValueError:
                return "Select an assignment before removing it.", gr.update(visible=False)
            title_text = escape(selected.get("title", "this assignment"))
            return (
                f"Remove **{title_text}** and all of its scheduled study blocks?",
                gr.update(visible=True),
            )

        def import_syllabus_pdf(file_path, progress=gr.Progress(track_tqdm=True)):
            if not file_path:
                message = "Choose a syllabus file first."
                return (
                    message, gr.update(), gr.update(), gr.update(), message,
                    gr.update(), gr.update(), *(gr.update() for _ in page_groups),
                )
            try:
                progress(0.05, desc="Checking the file")
                progress(0.15, desc="Reading syllabus text")
                progress(0.25, desc="Extracting assignment details")
                _, build = planner_controller.import_syllabus(file_path)
                progress(0.72, desc="Saving extracted assignments")
                notes = [
                    f"Extracted {len(build.tasks)} source-verified assignments.",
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
                schedule = {"saved": False, "message": "No assignments were ready to schedule."}
                schedule_note = schedule["message"]
                updated_events = gr.update()
                if build.tasks:
                    progress(0.82, desc="Scheduling extracted assignments")
                    try:
                        schedule = planner_controller.replan_saved_schedule()
                    except Exception:
                        schedule = {
                            "saved": False,
                            "message": "The assignments were saved, but scheduling failed. "
                            "Use Schedule on calendar to try again.",
                        }
                    if schedule["saved"]:
                        try:
                            updated_events = board_store.load_events()
                            schedule_note = "Verified study blocks are now on Calendar."
                        except BoardStorageError:
                            schedule_note = (
                                "A verified schedule was saved. Use Refresh to show it on Calendar."
                            )
                    else:
                        schedule_note = schedule["message"]
                        notes.append(
                            "Assignments are saved, but the calendar was not updated. "
                            + schedule["message"]
                            + " Use Schedule on calendar after reviewing availability or deadlines."
                        )
                message = " ".join(notes)
                assignment_note = (
                    f"Extracted and saved {len(build.tasks)} assignments. "
                    "They are listed below. "
                    + schedule_note
                )
                if build.pending:
                    assignment_note += "\n\nNeeds deadline clarification:\n" + "\n".join(
                        f"- {escape(item.title)}: {escape(item.question)}"
                        for item in build.pending
                    )
                progress(1, desc="Import complete")
                return (
                    message,
                    planner_controller.task_rows(),
                    planner_controller.task_snapshot(),
                    gr.update(choices=planner_controller.task_choices(), value=[]),
                    assignment_note,
                    gr.update(visible=False) if build.tasks else gr.update(visible=True),
                    updated_events,
                    *navigate("assignments" if build.tasks else "imports"),
                )
            except (PlannerIntegrationError, PlannerStorageError, ValueError) as exc:
                message = f"**Syllabus was not imported:** {escape(str(exc))}"
                return (
                    message, gr.update(), gr.update(), gr.update(), message,
                    gr.update(), gr.update(), *(gr.update() for _ in page_groups),
                )
            except Exception:
                message = "**Syllabus was not imported:** unexpected error."
                return (
                    message, gr.update(), gr.update(), gr.update(), message,
                    gr.update(), gr.update(), *(gr.update() for _ in page_groups),
                )

        def planner_settings(*values):
            try:
                return planner_controller.save_preferences(*values)
            except (PlannerIntegrationError, PlannerStorageError, ValueError) as exc:
                return f"**Preferences were not saved:** {escape(str(exc))}"
            except Exception:
                return "**Preferences were not saved:** unexpected error."

        def save_class_study_settings(recurrence, rows):
            try:
                return planner_controller.save_class_study_plan(rows, recurrence)
            except (PlannerIntegrationError, PlannerStorageError, ValueError) as exc:
                return f"**Class study targets were not saved:** {escape(str(exc))}"
            except Exception:
                return "**Class study targets were not saved:** unexpected error."

        def save_canvas_site(base_url):
            try:
                normalized = planner_controller.save_canvas_base_url(base_url)
                return (
                    normalized,
                    f"Saved Canvas site: `{escape(normalized)}`. Imports now need only your token.",
                    normalized,
                )
            except (PlannerIntegrationError, PlannerStorageError, ValueError) as exc:
                return gr.update(), f"**Canvas site was not saved:** {escape(str(exc))}", gr.update()
            except Exception:
                return gr.update(), "**Canvas site was not saved:** unexpected error.", gr.update()

        page_groups = [
            calendar_page, assignments_page, imports_page, chat_page, settings_page,
        ]
        planner_inputs = [
            plan_start, plan_end, available_days, available_from, available_until,
            daily_limit, minimum_session, maximum_session, preferred_hour,
            sleep_start_hour, sleep_end_hour,
        ]
        planner_outputs = [
            events, selected_event, details, status, triage_options,
            triage_request, triage_choice, triage_summary, apply_triage_button,
        ]

        def navigate(page_name):
            page_names = ["calendar", "assignments", "imports", "chat", "settings"]
            if page_name not in page_names:
                page_name = "calendar"
            return [gr.update(visible=name == page_name) for name in page_names]

        def show_assignment_modal():
            return gr.update(visible=True)

        def hide_assignment_modal():
            return gr.update(visible=False)

        def show_import_modal():
            return gr.update(visible=True)

        def hide_import_modal():
            return gr.update(visible=False)

        def generate_schedule(
            event_list, *values, progress=gr.Progress(track_tqdm=True)
        ):
            try:
                progress(0.05, desc="Preparing assignments and availability")
                progress(0.15, desc="Searching for a verified schedule")
                result = planner_controller.replan(*values)
                updated = event_list
                if result["saved"]:
                    progress(0.9, desc="Updating the calendar")
                    try:
                        updated = board_store.load_events()
                    except BoardStorageError:
                        result["message"] += " Use Refresh to reload the saved board."
                labels = [row["label"] for row in result["options"]]
                output = (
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
                        visible=bool(labels),
                    ),
                    result["summary"],
                    gr.update(interactive=bool(labels), visible=bool(labels)),
                )
                progress(1, desc="Schedule search complete")
                return output
            except (PlannerIntegrationError, PlannerStorageError, ValueError) as exc:
                progress(1, desc="Schedule search complete")
                return (
                    event_list, gr.update(), gr.update(),
                    f"**Schedule not changed:** {escape(str(exc))}",
                    [], None, gr.update(choices=[], value=None, interactive=False, visible=False),
                    "", gr.update(interactive=False, visible=False),
                )
            except Exception:
                progress(1, desc="Schedule search complete")
                return (
                    event_list, gr.update(), gr.update(),
                    "**Schedule not changed:** unexpected planning error.",
                    [], None, gr.update(choices=[], value=None, interactive=False, visible=False),
                    "", gr.update(interactive=False, visible=False),
                )

        def finish_assignment_schedule():
            return gr.update(interactive=True), *navigate("calendar")

        def combine_profile_schedule_status(saved_message, schedule_message):
            if "Preferences were not saved" in str(saved_message):
                return saved_message
            if not schedule_message:
                return saved_message
            return f"{saved_message}\n\n{schedule_message}"

        def show_triage_option(label, options):
            if not label or not isinstance(options, list):
                return ""
            selected = next(
                (
                    row for row in options
                    if isinstance(row, dict) and row.get("label") == label
                ),
                None,
            )
            if selected is None:
                return "Select an option to see its full proposed schedule."
            return selected.get(
                "description", "Full details are not available for this option."
            )

        def apply_schedule_option(label, options, request_data, event_list, *values):
            try:
                selected = next(row for row in options if row["label"] == label)
                if (
                    isinstance(request_data, dict)
                    and isinstance(request_data.get("_saved_profile_request"), dict)
                ):
                    notice = planner_controller.apply_saved_option(
                        selected["option"], request_data["_saved_profile_request"]
                    )
                else:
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
                    [], None, gr.update(choices=[], value=None, interactive=False, visible=False),
                    "", gr.update(interactive=False, visible=False),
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
                    [], None, gr.update(choices=[], value=None, interactive=False, visible=False),
                    "", gr.update(interactive=False, visible=False),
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
                def readable_time(value):
                    try:
                        parsed = datetime.fromisoformat(str(value).replace("Z", "+00:00"))
                        if parsed.tzinfo is not None:
                            parsed = parsed.astimezone(planner_controller.timezone)
                        return parsed.strftime("%a %b %d, %I:%M %p").replace(" 0", " ")
                    except (TypeError, ValueError):
                        return "time unavailable"

                def event_line(event):
                    if not isinstance(event, dict):
                        return None
                    title_text = escape(" ".join(str(event.get("title", "Calendar item")).split()))
                    start_text = readable_time(event.get("start"))
                    end_text = readable_time(event.get("end"))
                    kind = escape(str(event.get("type", "Calendar item")))
                    state = " · completed" if event.get("completed") else ""
                    return f"- **{title_text}** — {start_text} to {end_text} · {kind}{state}"

                data = result.data
                events_to_show = data.get("events") if isinstance(data, dict) else None
                if isinstance(events_to_show, list):
                    if events_to_show:
                        lines = [line for item in events_to_show if (line := event_line(item))]
                        output += "\n\n" + "\n".join(lines)
                    else:
                        output += "\n\nNo calendar items were found in that time range."
                    if data.get("truncated"):
                        output += "\n\nShowing the first 100 items."
                else:
                    candidates = data.get("candidates") if isinstance(data, dict) else None
                    conflicts = data.get("conflicts") if isinstance(data, dict) else None
                    items = candidates if isinstance(candidates, list) else conflicts
                    if isinstance(items, list) and items:
                        output += "\n\n" + "\n".join(
                            line for item in items if (line := event_line(item))
                        )
            return output

        def confirmation_summary(data):
            """Turn the internal confirmation payload into a readable user preview."""
            if not isinstance(data, dict):
                return "Review this change, then confirm or cancel."

            def clean(value):
                return " ".join(str(value or "").split())[:180]

            if data.get("action") == "remove_all_assignments":
                count = data.get("count", 0)
                try:
                    count = max(0, int(count))
                except (TypeError, ValueError):
                    count = 0
                names = data.get("assignments", [])
                lines = [
                    f"Remove {count} saved assignment(s) and their scheduled study blocks?"
                ]
                if isinstance(names, list) and names:
                    lines.extend(["", "Assignments:"])
                    lines.extend(f"• {clean(name)}" for name in names[:30] if clean(name))
                    if len(names) > 30:
                        lines.append(f"• …and {len(names) - 30} more")
                return "\n".join(lines)

            if data.get("action") == "remove_class_events":
                count = data.get("count", 0)
                try:
                    count = max(0, int(count))
                except (TypeError, ValueError):
                    count = 0
                classes = data.get("classes", [])
                lines = [f"Remove {count} class event(s) from Calendar?"]
                if isinstance(classes, list) and classes:
                    lines.extend(["", "Class events:"])
                    for item in classes[:30]:
                        if not isinstance(item, dict):
                            continue
                        title = clean(item.get("title"))
                        start = clean(item.get("start"))
                        end = clean(item.get("end"))
                        time_range = f" - {start} to {end}" if start and end else ""
                        if title:
                            lines.append(f"- {title}{time_range}")
                    if len(classes) > 30:
                        lines.append(f"- and {len(classes) - 30} more")
                return "\n".join(lines)

            before = data.get("before") if isinstance(data.get("before"), dict) else None
            after = data.get("after") if isinstance(data.get("after"), dict) else None
            action_labels = {
                "add": "Add calendar item",
                "edit": "Update calendar item",
                "move": "Move calendar item",
                "delete": "Remove calendar item",
                "mark_done": "Mark assignment complete",
                "mark_pending": "Mark assignment incomplete",
            }
            lines = [action_labels.get(data.get("action"), "Apply this calendar change")]
            old_title = clean(before.get("title")) if before else ""
            new_title = clean(after.get("title")) if after else ""
            title = new_title or old_title
            if title:
                if old_title and new_title and old_title != new_title:
                    lines.append(f"Title: {old_title} → {new_title}")
                else:
                    lines.append(f"Assignment/event: {title}")
            if before and after:
                if before.get("start") and before.get("end"):
                    lines.append(
                        f"Current time: {clean(before['start'])} to {clean(before['end'])}"
                    )
                if after.get("start") and after.get("end"):
                    lines.append(
                        f"New time: {clean(after['start'])} to {clean(after['end'])}"
                    )
            elif after and after.get("start") and after.get("end"):
                lines.append(f"Time: {clean(after['start'])} to {clean(after['end'])}")
            elif before and before.get("start") and before.get("end"):
                lines.append(
                    f"Scheduled time: {clean(before['start'])} to {clean(before['end'])}"
                )
            event_type = (after or before or {}).get("type")
            if event_type:
                lines.append(f"Type: {clean(event_type)}")
            completed = (after or {}).get("completed")
            if completed is not None:
                lines.append(f"Status: {'complete' if completed else 'not complete'}")
            return "\n".join(lines)

        def unchanged_chat_planner_ui():
            return (
                gr.update(), gr.update(), gr.update(), gr.update(), gr.update(),
                *(gr.update() for _ in page_groups),
            )

        def clear_chat_planner_ui():
            return (
                [], None,
                gr.update(choices=[], value=None, interactive=False, visible=False),
                "", gr.update(interactive=False, visible=False),
                *navigate("calendar"),
            )

        def send_message(text, history, session_id, pending, selected_id, event_list=None):
            event_list = event_list or []
            if not text or not text.strip():
                yield (
                    history, text, pending, gr.update(), gr.update(), event_list,
                    "Enter a message before sending.", *unchanged_chat_planner_ui(),
                )
                return
            if pending:
                yield (
                    history, text, pending, gr.update(), gr.update(), event_list,
                    "Confirm or cancel the pending change first.",
                    *unchanged_chat_planner_ui(),
                )
                return
            submitted = (history or []) + [{"role": "user", "content": text.strip()}]
            yield (
                submitted, gr.update(interactive=False), pending, gr.update(),
                gr.update(), event_list, "Waiting for a response...",
                *unchanged_chat_planner_ui(),
            )
            try:
                result = chat_controller.send(session_id, text, history, selected_id)
            except (ChatError, BoardStorageError) as exc:
                error = f"**Chat unavailable:** {exc}"
                yield (
                    submitted + [{"role": "assistant", "content": error}],
                    gr.update(value=text, interactive=True), pending, gr.update(),
                    gr.update(), event_list, error, *unchanged_chat_planner_ui(),
                )
                return
            if result.status == "rejected":
                yield (
                    submitted + [{"role": "assistant", "content": result.message}],
                    gr.update(value=text, interactive=True), pending, gr.update(),
                    gr.update(), event_list, result.message,
                    *unchanged_chat_planner_ui(),
                )
                return
            new_events = event_list
            notice = result.message
            refresh_statuses = {
                "schedule_completed", "triage_options", "availability_saved"
            }
            if result.status in refresh_statuses:
                try:
                    new_events = board_store.load_events()
                except BoardStorageError:
                    notice += " Use Refresh to reload the saved board."
            planner_ui = unchanged_chat_planner_ui()
            if result.status == "triage_options" and isinstance(result.data, dict):
                rows = result.data.get("options", [])
                labels = [
                    row["label"] for row in rows
                    if isinstance(row, dict) and row.get("label")
                ]
                planner_ui = (
                    rows,
                    {"_saved_profile_request": result.data.get("request")},
                    gr.update(
                        choices=labels,
                        value=labels[0] if labels else None,
                        interactive=bool(labels),
                        visible=bool(labels),
                    ),
                    result.data.get("summary", ""),
                    gr.update(interactive=bool(labels), visible=bool(labels)),
                    *navigate("calendar"),
                )
            elif result.status in ("schedule_completed", "availability_saved"):
                planner_ui = clear_chat_planner_ui()
            token = result.confirmation_token
            assistant_text = (
                notice if result.status in refresh_statuses
                else display_chat_result(result)
            )
            if result.status == "triage_options" and isinstance(result.data, dict):
                option_details = str(result.data.get("summary") or "").strip()
                if option_details:
                    assistant_text += "\n\n**Verified alternatives**\n\n" + option_details
                assistant_text += (
                    "\n\nTo apply one, open Calendar, select it under "
                    "**Schedule alternatives when tasks do not fit**, then press "
                    "**Apply selected alternative**."
                )
            yield (
                submitted + [{"role": "assistant", "content": assistant_text}],
                gr.update(value="", interactive=True),
                token,
                confirmation_summary(result.data) if token else "",
                gr.update(visible=bool(token)),
                new_events,
                "",
                *planner_ui,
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
            return (*show_event(event, event_list), gr.update(visible=True))

        def sync_selected_after_chat(event_list, event_id):
            if not event_id:
                return (
                    None,
                    gr.update(visible=False),
                    selected_item_context_text(event_list, None),
                    gr.update(visible=True),
                )
            try:
                selected = get_event(event_list or [], event_id)
            except ValueError:
                return (
                    None,
                    gr.update(visible=False),
                    selected_item_context_text(event_list, None),
                    gr.update(visible=True),
                )
            return (
                event_id,
                gr.update(visible=True),
                selected_item_context_text(event_list, event_id),
                gr.update(visible=True),
            )

        nav_calendar.click(lambda: navigate("calendar"), outputs=page_groups)
        nav_assignments.click(lambda: navigate("assignments"), outputs=page_groups)
        nav_chat.click(lambda: navigate("chat"), outputs=page_groups)
        nav_imports.click(lambda: navigate("imports"), outputs=page_groups)
        nav_settings.click(lambda: navigate("settings"), outputs=page_groups)
        profile_button.click(lambda: navigate("settings"), outputs=page_groups)
        import_many_button.click(show_import_modal, outputs=[import_modal])
        open_imports_button.click(show_import_modal, outputs=[import_modal])
        close_import_modal.click(hide_import_modal, outputs=[import_modal])
        open_add_assignment_button.click(
            show_assignment_modal, outputs=[assignment_modal]
        )
        close_assignment_modal.click(
            hide_assignment_modal, outputs=[assignment_modal]
        )
        previous.click(lambda day, mode: move_date(day, mode, -1), [selected_date, view], selected_date)
        next_button.click(lambda day, mode: move_date(day, mode, 1), [selected_date, view], selected_date)
        today_button.click(
            lambda: datetime.now(planner_controller.timezone).date(),
            outputs=selected_date,
        )
        refresh_button.click(
            refresh_schedule, [events], [events, selected_event, details, status]
        ).then(
            selected_item_context_text,
            inputs=[events, selected_event],
            outputs=[selected_item_context],
        ).then(
            sync_completion_feedback,
            inputs=[events, selected_event],
            outputs=[
                completion_feedback, completion_task_id,
                completion_actual_minutes, completion_feedback_status,
            ],
        )
        clear_selected_button.click(
            lambda: (None, gr.update(visible=False), "", gr.update(visible=True)),
            outputs=[selected_event, details, status, clear_selected_button],
        ).then(
            selected_item_context_text,
            inputs=[events, selected_event],
            outputs=[selected_item_context],
        ).then(
            sync_completion_feedback,
            inputs=[events, selected_event],
            outputs=[
                completion_feedback, completion_task_id,
                completion_actual_minutes, completion_feedback_status,
            ],
        )
        save.click(
            save_details, [events, selected_event, title, start, end, event_type],
            [events, *detail_outputs],
        )
        new_event_button.click(
            open_new_event, [selected_date], detail_outputs,
        )
        delete.click(
            delete_event, [events, selected_event],
            [events, selected_event, details, status],
        ).then(
            selected_item_context_text,
            inputs=[events, selected_event],
            outputs=[selected_item_context],
        ).then(
            sync_completion_feedback,
            inputs=[events, selected_event],
            outputs=[
                completion_feedback, completion_task_id,
                completion_actual_minutes, completion_feedback_status,
            ],
        )
        complete.click(
            mark_complete,
            [events, selected_event, actual_minutes],
            [events, completion, mark_assignment_done_button, status],
        ).then(
            sync_completion_feedback,
            inputs=[events, selected_event],
            outputs=[
                completion_feedback, completion_task_id,
                completion_actual_minutes, completion_feedback_status,
            ],
        )
        mark_assignment_done_button.click(
            mark_selected_assignment_done,
            inputs=[events, selected_event],
            outputs=[events, *detail_outputs],
        ).then(
            sync_completion_feedback,
            inputs=[events, selected_event],
            outputs=[
                completion_feedback, completion_task_id,
                completion_actual_minutes, completion_feedback_status,
            ],
        )
        save_completion_effort_button.click(
            save_assignment_effort,
            inputs=[
                events, completion_task_id, selected_event,
                completion_actual_minutes,
            ],
            outputs=[
                events, *detail_outputs, completion_feedback,
                completion_task_id, completion_actual_minutes,
                completion_feedback_status,
            ],
        ).then(
            selected_item_context_text,
            inputs=[events, selected_event],
            outputs=[selected_item_context],
        )
        skip_completion_effort_button.click(
            skip_assignment_effort,
            outputs=[
                completion_feedback, completion_task_id,
                completion_actual_minutes, completion_feedback_status, status,
            ],
        )
        remove_calendar_assignment_button.click(
            request_remove_calendar_assignment,
            inputs=[events, selected_event],
            outputs=[remove_assignment_confirmation_text, remove_assignment_confirmation],
        )
        cancel_remove_assignment_button.click(
            lambda: (gr.update(visible=False), ""),
            outputs=[remove_assignment_confirmation, remove_assignment_confirmation_text],
        )
        close_assignment_actions_button.click(
            lambda: gr.update(visible=False),
            outputs=[assignment_action_controls],
        )
        confirm_remove_assignment_button.click(
            remove_calendar_assignment,
            inputs=[events, selected_event],
            outputs=[
                planner_tasks_table, planner_task_snapshot, remove_assignment_choice,
                events, selected_event, details, planner_tasks_status,
                mark_assignment_done_button, remove_calendar_assignment_button,
                assignment_action_status, status,
            ],
        ).then(
            lambda: gr.update(visible=False),
            outputs=[remove_assignment_confirmation],
        ).then(
            selected_item_context_text,
            inputs=[events, selected_event],
            outputs=[selected_item_context],
        ).then(
            sync_completion_feedback,
            inputs=[events, selected_event],
            outputs=[
                completion_feedback, completion_task_id,
                completion_actual_minutes, completion_feedback_status,
            ],
        )
        add_assignment_button.click(
            add_assignment_from_form,
            inputs=[
                assignment_title_input, assignment_due_date_input,
                assignment_due_time_input, assignment_effort_input,
            ],
            outputs=[
                assignment_title_input, assignment_due_date_input,
                assignment_due_time_input, assignment_effort_input,
                planner_tasks_table, planner_task_snapshot, remove_assignment_choice,
                events, assignment_add_status, status, planner_tasks_status,
                assignment_modal, triage_options, triage_request, triage_choice,
                triage_summary, apply_triage_button, *page_groups,
            ],
        )
        schedule_assignments_button.click(
            lambda: (
                "Scheduling assignments from your saved availability...",
                gr.update(interactive=False),
            ),
            outputs=[planner_tasks_status, schedule_assignments_button],
        ).then(
            generate_schedule,
            inputs=[events, *planner_inputs],
            outputs=planner_outputs,
            show_progress="full",
        ).then(
            sync_saved_task_controls,
            outputs=[planner_tasks_table, planner_task_snapshot, remove_assignment_choice],
        ).then(
            finish_assignment_schedule,
            outputs=[schedule_assignments_button, *page_groups],
        ).then(
            selected_item_context_text,
            inputs=[events, selected_event],
            outputs=[selected_item_context],
        ).then(
            sync_completion_feedback,
            inputs=[events, selected_event],
            outputs=[
                completion_feedback, completion_task_id,
                completion_actual_minutes, completion_feedback_status,
            ],
        )
        load_canvas_button.click(
            load_canvas_todo,
            inputs=[canvas_url, canvas_token],
            outputs=[canvas_table, canvas_status, canvas_token, canvas_items],
        )
        import_canvas_button.click(
            import_canvas_assignments,
            inputs=[canvas_items, canvas_table, events],
            outputs=[
                canvas_import_status, planner_tasks_table, planner_task_snapshot,
                events, planner_status, planner_tasks_status, remove_assignment_choice,
                import_modal, *page_groups,
            ],
        )
        import_syllabus_button.click(
            import_syllabus_pdf,
            inputs=[syllabus_file],
            outputs=[
                syllabus_status, planner_tasks_table, planner_task_snapshot,
                remove_assignment_choice, planner_tasks_status, import_modal, events,
                *page_groups,
            ],
        )
        refresh_tasks_button.click(
            reload_planner_tasks,
            outputs=[
                planner_tasks_table, planner_task_snapshot, planner_tasks_status,
                remove_assignment_choice,
            ],
        )
        save_tasks_button.click(
            save_planner_task_details,
            inputs=[planner_tasks_table, planner_task_snapshot],
            outputs=[
                planner_tasks_table, planner_task_snapshot, planner_tasks_status,
                remove_assignment_choice,
            ],
        )
        remove_assignment_button.click(
            remove_saved_assignment,
            inputs=[remove_assignment_choice, events, selected_event],
            outputs=[
                planner_tasks_table, planner_task_snapshot, remove_assignment_choice,
                events, selected_event, details, planner_tasks_status,
                mark_assignment_done_button, remove_calendar_assignment_button,
                assignment_action_status, status,
            ],
        ).then(
            selected_item_context_text,
            inputs=[events, selected_event],
            outputs=[selected_item_context],
        ).then(
            sync_completion_feedback,
            inputs=[events, selected_event],
            outputs=[
                completion_feedback, completion_task_id,
                completion_actual_minutes, completion_feedback_status,
            ],
        )
        remove_all_button.click(
            remove_all_assignments,
            inputs=[remove_all_confirm, events, selected_event],
            outputs=[
                planner_tasks_table, planner_task_snapshot, remove_assignment_choice,
                events, selected_event, details, planner_tasks_status,
                mark_assignment_done_button, remove_calendar_assignment_button,
                assignment_action_status, status, remove_all_confirm,
            ],
        ).then(
            selected_item_context_text,
            inputs=[events, selected_event],
            outputs=[selected_item_context],
        ).then(
            sync_completion_feedback,
            inputs=[events, selected_event],
            outputs=[
                completion_feedback, completion_task_id,
                completion_actual_minutes, completion_feedback_status,
            ],
        )
        save_planner_button.click(
            planner_settings, inputs=planner_inputs, outputs=[planner_status]
        ).then(
            generate_schedule,
            inputs=[events, *planner_inputs],
            outputs=planner_outputs,
            show_progress="full",
        ).then(
            sync_saved_task_controls,
            outputs=[planner_tasks_table, planner_task_snapshot, remove_assignment_choice],
        ).then(
            combine_profile_schedule_status,
            inputs=[planner_status, status],
            outputs=[planner_status],
        ).then(
            lambda: navigate("calendar"),
            outputs=page_groups,
        )
        save_class_study_button.click(
            save_class_study_settings,
            inputs=[class_study_recurrence, class_study_table],
            outputs=[class_study_status],
        )
        save_canvas_site_button.click(
            save_canvas_site,
            inputs=[canvas_url_input],
            outputs=[canvas_url_input, canvas_site_status, canvas_url],
        )
        replan_button.click(
            lambda: (
                "Replanning the week from saved assignments and availability…",
                gr.update(interactive=False),
            ),
            outputs=[status, replan_button],
        ).then(
            generate_schedule,
            inputs=[events, *planner_inputs],
            outputs=planner_outputs,
            show_progress="full",
        ).then(
            lambda: gr.update(interactive=True),
            outputs=[replan_button],
        ).then(
            sync_saved_task_controls,
            outputs=[planner_tasks_table, planner_task_snapshot, remove_assignment_choice],
        ).then(
            selected_item_context_text,
            inputs=[events, selected_event],
            outputs=[selected_item_context],
        ).then(
            sync_completion_feedback,
            inputs=[events, selected_event],
            outputs=[
                completion_feedback, completion_task_id,
                completion_actual_minutes, completion_feedback_status,
            ],
        )
        apply_triage_button.click(
            apply_schedule_option,
            inputs=[triage_choice, triage_options, triage_request, events, *planner_inputs],
            outputs=planner_outputs,
        ).then(
            sync_saved_task_controls,
            outputs=[planner_tasks_table, planner_task_snapshot, remove_assignment_choice],
        ).then(
            selected_item_context_text,
            inputs=[events, selected_event],
            outputs=[selected_item_context],
        ).then(
            sync_completion_feedback,
            inputs=[events, selected_event],
            outputs=[
                completion_feedback, completion_task_id,
                completion_actual_minutes, completion_feedback_status,
            ],
        )
        triage_choice.change(
            show_triage_option,
            inputs=[triage_choice, triage_options],
            outputs=[triage_summary],
        )
        chat_inputs = [message, chatbot, chat_session, pending_confirmation, selected_event, events]
        chat_outputs = [
            chatbot, message, pending_confirmation, confirmation_preview,
            confirmation_group, events, chat_status,
            triage_options, triage_request, triage_choice, triage_summary,
            apply_triage_button, *page_groups,
        ]
        chat_add_button.click(lambda: "add ", outputs=[message])
        chat_replan_button.click(lambda: "replan", outputs=[message])
        chat_move_button.click(lambda: "move this assignment", outputs=[message])
        send.click(send_message, chat_inputs, chat_outputs).then(
            sync_saved_task_controls,
            outputs=[planner_tasks_table, planner_task_snapshot, remove_assignment_choice],
        ).then(
            sync_selected_after_chat,
            inputs=[events, selected_event],
            outputs=[selected_event, details, selected_item_context, clear_selected_button],
        )
        message.submit(send_message, chat_inputs, chat_outputs).then(
            sync_saved_task_controls,
            outputs=[planner_tasks_table, planner_task_snapshot, remove_assignment_choice],
        ).then(
            sync_selected_after_chat,
            inputs=[events, selected_event],
            outputs=[selected_event, details, selected_item_context, clear_selected_button],
        )
        confirm_outputs = [chatbot, events, pending_confirmation, confirmation_group, selected_event, details, chat_status]
        confirm_button.click(
            approve_chat,
            [chat_session, pending_confirmation, chatbot, events], confirm_outputs,
        ).then(
            sync_saved_task_controls,
            outputs=[planner_tasks_table, planner_task_snapshot, remove_assignment_choice],
        ).then(
            sync_selected_after_chat,
            inputs=[events, selected_event],
            outputs=[selected_event, details, selected_item_context, clear_selected_button],
        )
        cancel_button.click(
            cancel_chat,
            [chat_session, pending_confirmation, chatbot, events], confirm_outputs,
        ).then(
            sync_saved_task_controls,
            outputs=[planner_tasks_table, planner_task_snapshot, remove_assignment_choice],
        ).then(
            sync_selected_after_chat,
            inputs=[events, selected_event],
            outputs=[selected_event, details, selected_item_context, clear_selected_button],
        )
        calendar.click(
            select_calendar_event,
            inputs=events,
            outputs=[*detail_outputs, clear_selected_button],
        ).then(
            selected_item_context_text,
            inputs=[events, selected_event],
            outputs=[selected_item_context],
        ).then(
            sync_completion_feedback,
            inputs=[events, selected_event],
            outputs=[
                completion_feedback, completion_task_id,
                completion_actual_minutes, completion_feedback_status,
            ],
        )

        def load_page_data():
            current_date = datetime.now(planner_controller.timezone).date()
            try:
                saved_events = load_saved_board()
                calendar_message = ""
            except Exception:
                saved_events = gr.update()
                calendar_message = "**Calendar could not be refreshed from saved data.**"

            try:
                task_rows = planner_controller.task_rows()
                task_snapshot = planner_controller.task_snapshot()
                task_choices = gr.update(
                    choices=planner_controller.task_choices(), value=[]
                )
                task_message = f"Loaded {len(task_rows)} saved assignments."
            except Exception:
                task_rows = gr.update()
                task_snapshot = gr.update()
                task_choices = gr.update()
                task_message = "**Assignments could not be loaded from saved data.**"

            try:
                current_defaults = planner_controller.preference_defaults(current_date)
            except Exception:
                current_defaults = tuple(gr.update() for _ in planner_inputs)

            try:
                saved_canvas_site = planner_controller.canvas_base_url()
                canvas_message = ""
            except Exception:
                saved_canvas_site = gr.update()
                canvas_message = "**Canvas site could not be loaded from saved settings.**"

            try:
                class_study_rows = planner_controller.class_study_rows()
            except Exception:
                class_study_rows = gr.update()
            try:
                class_study_recurrence_value = planner_controller.class_study_recurrence()
            except Exception:
                class_study_recurrence_value = gr.update()

            return (
                saved_events,
                current_date,
                None,
                gr.update(visible=False),
                calendar_message,
                task_rows,
                task_snapshot,
                task_message,
                task_choices,
                *current_defaults,
                class_study_recurrence_value,
                class_study_rows,
                saved_canvas_site,
                saved_canvas_site,
                canvas_message,
            )

        app.load(
            load_page_data,
            outputs=[
                events,
                selected_date,
                selected_event,
                details,
                status,
                planner_tasks_table,
                planner_task_snapshot,
                planner_tasks_status,
                remove_assignment_choice,
                *planner_inputs,
                class_study_recurrence,
                class_study_table,
                canvas_url_input,
                canvas_url,
                canvas_site_status,
            ],
        )

    return app
