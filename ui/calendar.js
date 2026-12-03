let timeScroll = 8 * 60;

element.addEventListener("scroll", (event) => {
    if (event.target.classList.contains("timeline-scroll")) {
        timeScroll = event.target.scrollTop;
    }
}, true);

element.addEventListener("click", (event) => {
    const button = event.target.closest("button[data-event-id]");
    if (button && element.contains(button)) {
        trigger("click", {event_id: button.dataset.eventId});
    }
});

function restoreTimeScroll() {
    const scroller = element.querySelector(".timeline-scroll");
    if (scroller) {
        scroller.scrollTop = timeScroll;
    }
}

watch("value", restoreTimeScroll);
restoreTimeScroll();

function labelControls() {
    for (const [id, label] of [
        ["calendar-previous", "Previous"],
        ["calendar-next", "Next"],
        ["calendar-today", "Go to today"],
        ["calendar-refresh", "Refresh schedule"],
    ]) {
        const control = document.getElementById(id);
        const button = control && (control.matches("button") ? control : control.querySelector("button"));
        if (button) {
            button.setAttribute("aria-label", label);
            button.setAttribute("title", label);
        }
    }
}
requestAnimationFrame(labelControls);
watch("value", labelControls);
