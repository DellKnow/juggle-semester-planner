"""Gradio layout and interactions for the standalone UI prototype."""

from datetime import date, datetime

import gradio as gr

from .calendar_data import (
    calendar_weeks,
    complete_event,
    events_on_day,
    move_date,
    sample_events,
    save_event,
)


def create_app() -> gr.Blocks:
    today = date.today()
    with gr.Blocks(title="Juggle UI prototype") as app:
        events = gr.State(sample_events(today))
        selected_date = gr.State(today)
        selected_event = gr.State(None)

        gr.Markdown(
            "# Juggle\n"
            "**Prototype:** sample events and mock chat only. Changes reset on refresh."
        )
        with gr.Row():
            with gr.Column(scale=3, min_width=360):
                gr.Markdown("## Schedule")
                with gr.Row():
                    view = gr.Radio(
                        ["Day", "Week", "Month"], value="Week",
                        label="View", container=False,
                    )
                with gr.Row():
                    previous = gr.Button("Previous")
                    today_button = gr.Button("Today")
                    next_button = gr.Button("Next")
                    add_button = gr.Button("Add event", variant="primary")
                with gr.Column():
                    calendar_area = gr.Column()

            with gr.Column(scale=2, min_width=300):
                gr.Markdown("## Chat")
                gr.Markdown("Mock responses only; this is not connected to an LLM.")
                chatbot = gr.Chatbot(label="Conversation", height=400)
                message = gr.Textbox(label="Message", placeholder="Type a message")
                send = gr.Button("Send")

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
                actual_minutes = gr.Number(label="Actual minutes", minimum=1, precision=0)
                save = gr.Button("Save", variant="primary")
                complete = gr.Button("Mark complete")
                delete = gr.Button("Delete", variant="stop")
                close = gr.Button("Close")

        detail_outputs = [
            selected_event, details, title, start, end, event_type,
            actual_minutes, completion, delete, complete, status,
        ]

        def show_event(event):
            completed = (
                f"Completed in {event['actual_minutes']} minutes."
                if event["completed"] else "Not completed."
            )
            return (
                event["id"], gr.update(visible=True), event["title"],
                event["start"].replace("T", " "), event["end"].replace("T", " "),
                event["type"], event["actual_minutes"], completed,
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
                updated, saved_id = save_event(
                    event_list, event_id, name, start_text, end_text, kind
                )
            except ValueError as exc:
                return (
                    event_list, event_id, *(gr.update() for _ in detail_outputs[1:-1]),
                    f"**Could not save:** {exc}",
                )
            saved = next(event for event in updated if event["id"] == saved_id)
            return (updated, *show_event(saved)[:-1], "Event saved in this session.")

        def delete_event(event_list, event_id):
            if not any(event["id"] == event_id for event in event_list):
                return event_list, event_id, gr.update(), "**Could not delete:** Event not found."
            return (
                [event for event in event_list if event["id"] != event_id],
                None, gr.update(visible=False), "Event deleted from this session.",
            )

        def mark_complete(event_list, event_id, minutes):
            try:
                updated = complete_event(event_list, event_id, minutes)
            except ValueError as exc:
                return event_list, gr.update(), f"**Could not complete:** {exc}"
            return updated, f"Completed in {int(minutes)} minutes.", "Completion recorded for this session."

        def send_message(text, history):
            if not text or not text.strip():
                return history, "", "Enter a message before sending."
            return (
                (history or []) + [
                    {"role": "user", "content": text.strip()},
                    {"role": "assistant", "content": "Mock response: I received your message. The LLM is not connected yet."},
                ],
                "",
                "",
            )

        previous.click(lambda day, mode: move_date(day, mode, -1), [selected_date, view], selected_date)
        next_button.click(lambda day, mode: move_date(day, mode, 1), [selected_date, view], selected_date)
        today_button.click(date.today, outputs=selected_date)
        add_button.click(new_event, outputs=detail_outputs)
        close.click(lambda: (None, gr.update(visible=False), ""), outputs=[selected_event, details, status])
        save.click(
            save_details, [events, selected_event, title, start, end, event_type],
            [events, *detail_outputs],
        )
        delete.click(delete_event, [events, selected_event], [events, selected_event, details, status])
        complete.click(mark_complete, [events, selected_event, actual_minutes], [events, completion, status])
        send.click(send_message, [message, chatbot], [chatbot, message, status])
        message.submit(send_message, [message, chatbot], [chatbot, message, status])

        with calendar_area:
            @gr.render(inputs=[events, selected_date, view])
            def render_calendar(event_list, day, mode):
                weeks = calendar_weeks(day, mode)
                if mode == "Month":
                    label = day.strftime("%B %Y")
                elif mode == "Week":
                    label = f"{weeks[0][0]:%b %d, %Y} - {weeks[0][-1]:%b %d, %Y}"
                else:
                    label = day.strftime("%A, %B %d, %Y")
                gr.Markdown(f"### {label}")
                for week in weeks:
                    with gr.Row():
                        for cell_day in week:
                            with gr.Column(min_width=90, variant="panel"):
                                day_label = cell_day.strftime("%a %b %d")
                                if mode == "Month" and cell_day.month != day.month:
                                    day_label += " (adjacent month)"
                                gr.Markdown(f"**{day_label}**")
                                for event in events_on_day(event_list, cell_day):
                                    event_start = datetime.fromisoformat(event["start"])
                                    event_end = datetime.fromisoformat(event["end"])
                                    prefix = "Done: " if event["completed"] else ""
                                    if event_start.date() != event_end.date():
                                        event_time = f"{event_start:%b %d %H:%M} - {event_end:%b %d %H:%M}"
                                    else:
                                        event_time = f"{event_start:%H:%M}-{event_end:%H:%M}"
                                    button = gr.Button(
                                        f"{event_time} {prefix}{event['title']}",
                                        size="sm",
                                    )
                                    button.click(
                                        lambda item=event: show_event(item),
                                        outputs=detail_outputs,
                                    )

    return app
