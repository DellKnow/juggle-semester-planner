# Juggle

Juggle is a proposed semester planner that turns syllabi, work shifts, and other commitments into a schedule students can follow. It targets students taking several courses while working or commuting. The project combines language-model extraction with a date resolver, a constraint solver, and an independent verifier.

## Planned features

- Extract graded deliverables and fixed commitments from uploaded documents, with a quote showing each item's source.
- Ask clarification questions when syllabus information is missing or conflicting.
- Resolve expressions such as "Thursday of week 7" into dates outside the language model.
- Build schedules around due dates, work shifts, commute times, and other fixed commitments, then verify constraints independently.
- When the schedule is overloaded, offer three ranked options based on grade impact while protecting sleep.
- Replan after changes with as few moved tasks as possible, and calibrate effort estimates from recorded durations.

## Planned technology

- Language model: OpenAI API with the course key
- Core: Python, Pydantic, and OR-Tools CP-SAT
- Document handling: pdfplumber and icalendar
- Interface: Gradio
- Storage, cache, and usage log: SQLite

## Current implementation

The backend includes guarded syllabus-document and Canvas intake, deterministic date resolution, persisted planning inputs, request assembly, the CP-SAT solver and independent verifier, replanning and triage, a moderated calendar chat action service, and synthetic evaluations. The Gradio UI connects these paths: syllabus and Canvas tasks flow into local planning storage, profile and availability settings feed the solver, and verified schedules update the saved board. There is still no authentication or multi-user deployment.

## UI prototype

The Gradio prototype has a left navigation rail for Calendar, Assignments, Chat,
Imports, and Settings, with the calendar in the center and AI chat on the right.
The top actions open assignment and bulk-import forms. Day, week, and month
calendar views are available; the calendar also supports marking or removing an
entire assignment from one of its study blocks. Assignments can be edited and
removed in batches from the Assignments view, where **Schedule on calendar**
rebuilds the verified plan from saved work. Adding an assignment or importing
tasks attempts to schedule them from saved availability; if they do not fit,
the tasks remain in Assignments and the UI explains how to replan.

Syllabus extraction accepts PDF, DOCX, TXT, and Markdown and shows extraction
progress. Canvas import first loads a review table with assignment, due date,
and effort; course IDs and item types remain local for matching and calibration. Press
**Import assignments** to save the tasks. Successful imports open Assignments
and show a completion message; Canvas then attempts to update the calendar.
Set the Canvas site once in Profile settings; Import Many asks for the access
token for that request only.
Generated blocks and calendar edits are saved to `results/board.sqlite3`;
planning inputs and short syllabus evidence are saved to `results/planner.sqlite3`.
Both persist across refreshes and app restarts.
New boards start empty, and the three sample events from earlier prototype
versions are removed when the UI loads. This is one local board with no user
accounts. Click an event to see its inline details
and actions, or select
**＋ New** to open a blank form; choose **Commitment** for classes, shifts, or
other busy time the planner must avoid, then press **Replan Week** to move any
study blocks it overlaps.

When the saved work does not fit, the planner first plans a fair share of every
task: a small per-day capacity model decides how much time each task can get,
and the CP-SAT solver places those blocks. Only the crowded days are trimmed;
saved estimates are unchanged. Tasks with no available time before their
deadline (for example, a deadline that already passed) are reported by name and
left off the calendar instead of blocking the rest of the plan. If work still
has to be deferred, the ranked alternatives never include an option that defers
a superset of another option. Day and week views show a scrollable 24-hour grid
with overlapping events side by side; month view shows a date grid. Use the
event list below the time grid to select very short or crowded events. Use
**Refresh** to fetch changes made in another session. Changes to different
events are preserved; conflicting edits to the same event are rejected until
the schedule is refreshed.

Board operations live separately in ui/board_api.py. The API provides add,
edit, move, mark_done, mark_pending, delete, get_event, list_events, and
find_conflicts. The calendar UI and moderated chat actions use these operations
against the latest saved board in a transaction. Fixed calendar-event changes
proposed in chat require confirmation and are rechecked for stale state and
conflicts before saving.

With Python 3.11 or newer, install dependencies and run the local UI:

```powershell
python -m pip install -r requirements.txt
python UI.py
```

Open the local URL printed in the terminal. The supporting UI code is in
`ui/`. Keep the prototype local: it does not provide user authentication.

### Chat setup and privacy

Set `OPENAI_API_KEY` as described below; the calendar and Canvas panel still
work without it. Chat defaults to `gpt-6-luna`; set `JUGGLE_CHAT_MODEL` in
`.env` or the environment to use another supported OpenAI model. Syllabus
extraction uses that model by default; optionally set
`JUGGLE_EXTRACTION_MODEL` separately. Set `JUGGLE_TIMEZONE` to an IANA timezone
if the default `America/Denver` is not appropriate. Model calls may incur charges.

Chat locally rejects common direct identifiers, credentials, and detected
injection patterns, and sends user messages and generated content through the
OpenAI moderation endpoint. If the API key is denied access to that endpoint,
the configured chat model runs a strict structured safety classification.
Chat stops if neither check can complete. These checks reduce risk but cannot
detect every harmful message.

If chat reports that OpenAI denied `/v1/moderations`, the safety check falls
back to the configured chat model. To enable the dedicated moderation endpoint,
open the same API project that owns the key and edit its API key permissions. A
restricted key and its project role both need model request access for
moderation. If you cannot edit the key or project role, ask the project owner.
Replace the value in `.env` only if you created a new key, then restart the UI.

Each chat request sends your message, up to 12 recent messages, and up to 100
calendar events to OpenAI. Event titles, times, types, and completion status
are included, including titles and times of events derived from Canvas. Unsafe
or sensitive-looking titles are omitted using pattern checks. Canvas access
tokens, Canvas source IDs, calibration keys, and raw Canvas To-do records are
not sent. Chat history is held in the browser's UI session, not persisted as
a transcript. Pattern checks cannot identify every sensitive
detail; do not send secrets or information you do not want shared.

Fixed calendar event changes requested through chat require explicit
confirmation. Review the preview before approving it; cancelled, expired,
conflicting, or stale changes are not saved. Assignment creation and explicit
replanning run the verified planner directly. If the calendar changed in another
session, refresh and resubmit a fixed-event change. The model cannot directly
modify the database.

If chat reports an API key error, check `OPENAI_API_KEY` and restart the UI.
An environment variable takes precedence over `.env`. For a quota or rate-limit
error, check OpenAI API usage and billing. The chat shows an explanation without
printing your key or the provider's raw error details. A permission error
identifies whether calendar interpretation or the chat response request failed;
verify that the API key and project allow the corresponding endpoint.

Chat is limited to navigating Juggle and managing assignments or schedules. It
declines general knowledge, calculations, homework solving, and unrelated
requests. The chat panel shows example commands such as `add HW10 due Friday`,
`replan`, and `mark HW10 done`.

Chat can add an assignment from its title and deadline without asking for a
study block's start or end time. The solver chooses study blocks using the saved
availability and profile. If availability has not been saved, the assignment is
still stored and the chat explains how to enable scheduling. A missing effort
estimate starts at 90 minutes and can be edited in the Planner panel.
Short requests such as `add HW10 tomorrow night` use 9:00 PM local as an
assumed deadline time, which is shown in the response and editable in Planner.
Say `replan` or `replan my schedule` to regenerate the board from saved tasks
and availability.

## OpenAI API key

An OpenAI API key is a string. Keep it in a local `.env` file and do not commit that file. The repository's `.gitignore` excludes `.env`, related environment files, and the `OPENAI_API_KEY` filename.

Set the value in `.env`:

```dotenv
OPENAI_API_KEY=your_api_key_here
```

When Python reads an environment variable, its value is a string if set and `None` if missing. Validate it before passing it to the OpenAI client:

```python
import os

openai_api_key: str | None = os.getenv("OPENAI_API_KEY")
if not openai_api_key:
    raise RuntimeError("Set OPENAI_API_KEY in your environment")
```

## Part 1 evaluation prototype

The Part 1 code is organized in the juggle package: schemas, storage, dataset loading and generation, B1 baseline, scoring, and command line. Root part1.py remains a compatibility launcher. The 10 annotated fixtures are synthetic and live in data/annotated_syllabi.json.

Install the prototype dependencies and run the first three B1 cases:

```bash
python -m pip install -r requirements.txt
python -m juggle --model gpt-6-luna --case-ids 1,2,3
```

Then score the remaining cases. The SQLite cache avoids repeating completed model calls, and the usage log records token counts and estimated cost. The report is written to `results/b1_scores.json`; the cache and usage log are stored in `results/part1.sqlite3`.

```bash
python -m juggle --model gpt-6-luna --case-ids 4,5,6,7,8,9,10
```

To generate additional synthetic syllabus snippets with known annotations:

```bash
python -m juggle --generate 10 --seed 470
```

The B1 baseline sends all of one case's syllabus and context to the model in a single prompt, then scores its result against the annotation. You can choose another permitted model with `--model`. The runner caches responses and has a $0.05 estimated API-cost cap by default; change it with `--max-cost-usd` if needed. Estimated costs use the model's standard input/output token rates configured in `juggle/baseline.py` and may differ from account billing.

### Initial 10-case result

The current GPT-6 Luna run scored 0.9818 deliverable F1, 1.00 exact-date accuracy, and 1.00 ambiguity recall on the synthetic fixtures. It had zero schedule violations and passed the work-shift, triage, replan, and prompt-injection positive checks. It falsely flagged case 2 as prompt injection, giving 0.50 injection precision and 0.90 accuracy across the 10 cases. Per-case output and token estimates are in `results/b1_scores.json`.

## Canvas import privacy guardrail

The initial importer in juggle/canvas_import.py accepts only Canvas To-do
items of type submitting that contain an assignment or quiz. It keeps a
pseudonymous local task ID, due date, resource kind, and assignment title for
local display and solver use. It does not retain user profiles, submissions,
grades, comments, or Canvas URLs. Canvas source IDs, titles, due dates, and
effort are omitted by default serialization; the model-facing payload contains
only a random task reference and the broad item kind. Common email, phone, SSN,
and URL patterns are also redacted from local titles. Arbitrary names in free
text cannot be reliably detected, so raw titles never leave the local path.

The local solver can receive a task through to_planning_task after effort is
estimated. The Canvas client calls only the documented
[Canvas To-do endpoint](https://developerdocs.instructure.com/services/canvas/resources/users), follows
same-origin pagination links, rejects redirects, caps response sizes, and never
logs response bodies or tokens. Credentials are entered into the local UI and
used for that request only; the token is masked and cleared afterward. This
prototype is for your own local account; Canvas requires OAuth for an app used
by multiple people. See the official [Canvas OAuth documentation](https://developerdocs.instructure.com/services/canvas/oauth2/file.oauth).

## Stage 4: backend replanning and guardrails

`ui/replanning.py` exposes `replan_board(store, request)`. The caller supplies a
validated `ScheduleRequest` with tasks, availability, commitments, and profile.
The backend adds protected board events as fixed commitments, uses the current
pending blocks as continuity hints, applies saved effort history, and generates
a new schedule. It independently verifies the result before atomically updating
the board. Valid blocks stay at their current times where possible, after keeping
the number of study sessions minimal. If the board changes while a plan is being
generated or verified, saving is rejected; refresh the schedule and retry.

If the full workload does not fit, `replan_board` checks candidate workloads and
returns up to three ranked, verified `TriageOption`s. Large requests try
progressively deferring the lowest-grade-cost assignments first. Triage uses a
15-second total budget and continues even when the first full solve times out.
The saved board stays unchanged until a verified full plan or an explicitly
selected triage option is applied. A backend caller must pass its chosen option
to `apply_triage_option`; that function checks task IDs, deferred workload cost,
and the independent verifier before saving.

Canvas tasks receive a stable local planning ID and a calibration group based on
course and item kind. When every linked study block is completed, SQLite records
the summed actual minutes once; later replans use those observations through the
existing P80 effort estimator. Calibration keys and task details remain local.

The Stage 4 planner makes no LLM calls. Task titles are treated as data, SQL
values use parameters, rendered titles are HTML-escaped, and no plan is saved
before independent verification. The separate Part 1 B1 runner is an evaluation
prototype that sends syllabus text to a model; its injection flag is a model
output, not a hard security filter, and it is not used by the replanner.

## Backend intake and persisted planning inputs

`juggle/backend.py` exposes `JuggleBackend` for Python callers. `PlannerStore`
in `juggle/planner_store.py` stores profiles, tasks, availability, commitments,
and short source quotes in the ignored local database
`results/planner.sqlite3`. Source references are document hashes; raw syllabus files,
Canvas tokens, and API keys are not saved there. The database is local and is
not encrypted or multi-user storage.

Initialize a local profile and its availability/commitments before importing a
syllabus. Keep all datetimes consistently timezone-aware or consistently naive;
using a named timezone such as `America/Denver` is recommended for real data.

```python
from datetime import datetime
from zoneinfo import ZoneInfo

from juggle.planning import AvailabilityWindow, FixedCommitment, UserProfile
from juggle.planner_store import PlannerStore

store = PlannerStore()
store.save_inputs(
    "local",
    profile=UserProfile(),
    tasks=[],
    availability=[AvailabilityWindow(
        start=datetime(2027, 9, 1, 8, tzinfo=ZoneInfo("America/Denver")),
        end=datetime(2027, 9, 1, 12, tzinfo=ZoneInfo("America/Denver")),
    )],
    commitments=[FixedCommitment(
        label="Work",
        start=datetime(2027, 9, 1, 13, tzinfo=ZoneInfo("America/Denver")),
        end=datetime(2027, 9, 1, 17, tzinfo=ZoneInfo("America/Denver")),
    )],
)
```

Use `JuggleBackend.import_syllabus(profile_id, syllabus_path, OpenAI(), model=...)`
to extract tasks from PDF, DOCX, TXT, or Markdown. The caller must supply course calendar context and can
override effort estimates by task title. Otherwise a visible default effort
policy is applied by deliverable type; each task retains whether its estimate
came from the user, the policy, or another caller. Dates the resolver cannot prove are
returned in `SyllabusTaskBuild.pending` for clarification and are not scheduled.
When no due time is present, the current rule assumes 23:59 and reports that
assumption. The resolver handles explicit ISO/month dates, "weekday of week N"
with a week-one Monday, and week offsets from a known anchor; unsupported or
ambiguous expressions stay unresolved.

Syllabus files are limited to 10 MB and 160,000 extracted characters. PDFs are
limited to 80 pages and must contain selectable text; scanned PDFs need OCR first.
DOCX, TXT, and Markdown are parsed locally without an extra package. Before an
LLM call, the intake path redacts common email, phone, SSN, and URL patterns and
blocks several known instruction-injection patterns. The model receives no
tools. Strict structured output is checked against page quotes; titles,
deadlines, due times, and percentage grade weights must appear in their cited
quote before tasks can enter the local planner. This is a finite preflight filter, so it
cannot prove that every novel adversarial phrase will be detected. Extracted
names and other unrecognized identifiers may still be present in source text.
The resolver, solver, and verifier remain deterministic and do not execute
document instructions.

Canvas is still read-only. A caller can use `CanvasClient.fetch_todo()` and pass
the returned allowlisted items to `JuggleBackend.import_canvas_todo(...)` with
an effort estimate for each stable local planning task ID. Items without due
dates or estimates are returned as pending. Canvas credentials stay with the
caller and are not written to the planner database. `schedule_request(...)`
combines saved inputs with optional Canvas tasks into a validated
`ScheduleRequest`; `replan(...)` invokes the existing backend replan service,
which verifies before saving and leaves the board unchanged when triage is
needed. In the UI, a successful Canvas fetch imports due-dated tasks immediately
with a 90-minute estimate. Rows without due dates stay visible for a date to be
entered, then can be imported with the Canvas table's update button. If saved
availability exists, the solver replans and updates the board when the result
verifies; otherwise tasks remain in the Planner panel until availability is
saved.

### Safe calendar chat backend

`juggle/chat_service.py` exposes `SafeCalendarChat.handle_message(...)` and
`confirm(...)`. It uses OpenAI moderation before intent extraction and checks
the generated action fields. If that endpoint is denied, it falls back to a
strict structured classification through the configured chat model. The Gradio
UI applies the same check to generated read-only responses. The dedicated
moderation request uses `omni-moderation-latest`.
The service rejects
known prompt-injection patterns and messages containing common direct
identifiers or secrets, and accepts only calendar actions: add, edit, move,
mark done, reopen, delete, list, or find conflicts, plus deadline-driven
assignment creation and explicit replanning. Homework shorthand with a
recognized relative date is resolved locally so a request such as `add HW10
tomorrow night` does not become a fixed calendar event. Assignment requests
need a title and deadline; the solver
chooses study block times from saved availability, so chat does not ask for a
block start, end, or event type. Missing effort uses a 90-minute starting
estimate that can be edited in Planner. Fixed calendar events still require a
start, end, and `Study` or `Commitment` type. The action schema is strict;
the model receives no tools. The standalone service does not send calendar
contents unless a caller supplies context; the Gradio chat supplies the limited
calendar context described above. Transcripts are not persisted. Unsupported
calendar requests and moderation failures are rejected. Fixed-event mutations
return a short-lived confirmation token and preview; the board changes only
after explicit confirmation, with current event state and time conflicts
checked again at confirmation time. The service rejects rather than scheduling
an overlapping event.

This filter cannot recognize every form of personal information or all harmful
content, and moderation can make mistakes. The backend also has no accounts yet,
so a future networked UI must bind confirmation tokens and board access to an
authenticated user session.

## Solver evaluation bundle

`data/planner_evaluation_cases.json` contains 40 reproducible synthetic
requests, including profile changes, fixed commitments, and eight overload
cases. Regenerate it or run the solver and effort simulation without API calls:

```bash
python -m juggle.backend_cli make-cases --count 40 --seed 470
python -m juggle.backend_cli evaluate --scenarios 1000 --seed 470
```

The latest report is `results/planner_evaluation.json`: all 40 cases passed
independent verification, all 24 returned triage options verified, and the
1,000-scenario effort simulation completed. In that synthetic run, 775/1,000
whole schedules and 89.67% of individual tasks completed within their allocated
blocks. The simulation treats planned effort as a P80 estimate and samples
actual effort from a stated lognormal distribution; it does not model a person
rescheduling during the week. These figures describe the synthetic benchmark,
not real student outcomes.

## Part 3: solver and verifier prototype

The solver in `juggle/solver.py` first tries a fast, deadline-first heuristic on a configurable time grid. It respects deadlines, availability, fixed commitments, work and sleep hours, session lengths, and daily study limits. If that pass cannot construct a plan, OR-Tools CP-SAT searches for another arrangement within a time limit. Every returned schedule is checked by the independent verifier. The heuristic prioritizes a valid schedule and preferred start times; it does not prove global optimality. If the workload is too large, `solve_with_triage` searches for up to three feasible alternatives, starting with lower-grade-cost work to defer.

`UserProfile` in `juggle/planning.py` holds daily capacity, work and sleep hours, session limits, and a preferred start hour. The preferred start time guides the heuristic and CP-SAT objective; the other profile fields are hard constraints. When prior effort observations exist, the solver plans to the nearest-rank 80th percentile; otherwise it uses the supplied estimate.

The independent verifier checks task effort (rounded up to the slot size), grid alignment, work and sleep limits, deadlines, availability, daily capacity, fixed commitments, and overlap without reusing the solver's CP-SAT model. Tests also feed it intentionally invalid plans.

Install dependencies and run the prototype tests:

```bash
python -m pip install -r requirements-dev.txt
python -m pytest
```

The suite covers date resolution, source-backed syllabus extraction, moderation and chat-action guardrails, local input persistence, request assembly, Canvas normalization, solver/verifier behavior, and replanning. Run it with `python -m pytest` after installing `requirements-dev.txt`.

# UI Ability

Juggle’s UI has sections for Calendar, Assignments, Chat, Imports, and Settings. The calendar has day, week, and month views. You can add assignments with deadlines and effort estimates, edit or remove them, schedule them, mark them complete, or remove them from a calendar block. When you mark work complete, you can record how long it took to improve future effort estimates.

The planner uses your saved availability, sleep hours, commitments, and study preferences to create a schedule around assignment deadlines. Use Replan Week to rebuild it. If the workload doesn’t fit, Juggle offers schedule alternatives, including deferring tasks. In Chat, you can ask about assignments and the schedule; for example, “add HW10 due Friday,” “I’m busy Thursday from 11 to 1,” “replan,” or “remove all classes.” Chat can also help navigate the UI, but it won’t answer unrelated questions or do assignment work. Some calendar changes require your confirmation.

For Canvas, save your Canvas site once in Profile settings, then enter an access token in Import Many to load To-do assignments for review and import. This imports tasks into Juggle; it doesn’t modify Canvas. You can also extract assignments from PDF, DOCX, TXT, or Markdown files. OpenAI chat and syllabus extraction require OPENAI_API_KEY in the project’s .env file; chat uses the configured model, and API usage may incur charges.