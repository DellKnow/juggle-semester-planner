let timeScroll = 8 * 60;

element.addEventListener("scroll", (event) => {
    if (event.target.classList.contains("timeline-scroll")) {
        timeScroll = event.target.scrollTop;
    }
}, true);

element.addEventListener("click", (event) => {
    const button = event.target.closest("button[data-event-id]");
    if (button && element.contains(button)) {
        window.__jugglePendingDetailScroll = true;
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

function syncWorkspaceDecorations() {
    for (const [pageSelector, navId] of [
        [".calendar-workspace-page", "nav-calendar"],
        ["#assignments-page", "nav-assignments"],
        ["#imports-page", "nav-imports"],
        ["#chat-page", "nav-chat"],
        ["#settings-page", "nav-settings"],
    ]) {
        const page = document.querySelector(pageSelector);
        const nav = document.getElementById(navId);
        const button = nav && (nav.matches("button") ? nav : nav.querySelector("button"));
        if (!button) continue;
        // Hidden Gradio pages may be removed from the DOM entirely. Treat a
        // missing page as inactive so its previous nav highlight is cleared.
        const active = Boolean(
            page && page.offsetParent !== null && getComputedStyle(page).display !== "none"
        );
        if (active) button.setAttribute("aria-current", "page");
        else button.removeAttribute("aria-current");
    }

    for (const id of ["calendar-status", "triage-summary"]) {
        const panel = document.getElementById(id);
        if (panel) {
            const shouldHide = !panel.textContent.trim();
            if (panel.hidden !== shouldHide) panel.hidden = shouldHide;
        }
    }

    const clearSelection = document.querySelector("#clear-selected-item");
    const selectedContext = document.querySelector("#chat-selected-item");
    if (clearSelection && selectedContext) {
        const hasSelection = !selectedContext.textContent.includes("No calendar item selected");
        clearSelection.style.display = hasSelection ? "" : "none";
    }

    if (window.__jugglePendingDetailScroll) {
        const details = document.getElementById("event-details-title");
        if (details && details.offsetParent !== null) {
            window.__jugglePendingDetailScroll = false;
            details.scrollIntoView({behavior: "smooth", block: "center"});
        }
    }
}

const workspaceObserver = new MutationObserver(syncWorkspaceDecorations);
workspaceObserver.observe(document.body, {
    subtree: true,
    childList: true,
    attributes: true,
    attributeFilter: ["style", "class", "hidden"],
});
syncWorkspaceDecorations();
