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

The repository contains the Part 1 evaluation prototype, a Part 3 solver/verifier, a Stage 4 backend replanner, a standalone Gradio UI, a read-only Canvas To-do connector, and local SQLite persistence for the schedule board. Document upload, date resolution, LLM integration in the product, user accounts, and a UI for choosing triage options are not yet connected.

## UI prototype

The standalone Gradio prototype uses sample calendar events and mock chat
responses. Its Canvas To-do panel imports read-only submission items when you
click Load Canvas To-do; it does not create schedule blocks. Board changes are
saved to `results/board.sqlite3` and persist across refreshes and app restarts.
Sample events are seeded only when the board database is first created. This is
one local board with no user accounts. Click an event to see its inline details
and actions, or select
**+** to open a blank form. Day and week views show a scrollable 24-hour grid
with overlapping events side by side; month view shows a date grid. Use the
event list below the time grid to select very short or crowded events.

Board operations live separately in `ui/board_api.py`. Its add, edit, move,
completion, delete, list, and conflict methods return updated event lists. The
UI persists successful changes through `ui/board_storage.py`. The ignored
database at `results/board.sqlite3` stores event titles, dates, types, task
links, completion state, and actual effort.

With Python 3.11 or newer, install dependencies and run the local UI:

    python -m pip install -r requirements.txt
    python UI.py

Open the local URL printed in the terminal and expand Canvas To-do. Enter your
Canvas site origin (for example, `https://canvas.yourschool.edu`) and your
own access token, then select Load Canvas To-do. You can generate a personal
token in Canvas under Profile menu > Approved Integrations. The password field is
cleared after the request; the prototype does not write the token to disk or
schedule data. Canvas
allows manually generated tokens for testing your own app, while apps used by
multiple people must use OAuth. The supporting UI code is in
`ui/`. Keep the prototype local: it does not provide user authentication.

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
the number of study sessions minimal.

If the full workload does not fit, `replan_board` returns up to three ranked,
verified `TriageOption`s and leaves the saved board unchanged. A backend caller
must pass its chosen option to `apply_triage_option`; that function checks task
IDs, deferred workload cost, and the independent verifier before saving. No UI
selector has been added yet.

Canvas tasks receive a stable local planning ID and a calibration group based on
course and item kind. When every linked study block is completed, SQLite records
the summed actual minutes once; later replans use those observations through the
existing P80 effort estimator. Calibration keys and task details remain local.

The Stage 4 planner makes no LLM calls. Task titles are treated as data, SQL
values use parameters, rendered titles are HTML-escaped, and no plan is saved
before independent verification. The separate Part 1 B1 runner is an evaluation
prototype that sends syllabus text to a model; its injection flag is a model
output, not a hard security filter, and it is not used by the replanner.

## Part 3: solver and verifier prototype

The solver in `juggle/solver.py` uses OR-Tools CP-SAT on a configurable time grid. It places tasks in one or more sessions and treats deadlines, availability, fixed commitments, work hours, sleep, session lengths, and daily study capacity as hard constraints. Every generated plan is checked by the independent verifier before it is returned. If the full workload does not fit, `solve_with_triage` searches for up to three feasible alternatives ordered by deferred grade weight. Search is bounded; with larger task sets, options are ranked among the candidate subsets checked.

`UserProfile` in `juggle/planning.py` holds daily capacity, work and sleep hours, session limits, and a preferred start hour. The start preference is a soft objective; the other profile fields are hard constraints. Tests compare morning and afternoon preferences, daily capacity, widened work hours with protected sleep, and effort-history changes. When prior effort observations exist, the solver plans to the nearest-rank 80th percentile; otherwise it uses the supplied estimate.

The independent verifier checks task effort (rounded up to the slot size), grid alignment, work and sleep limits, deadlines, availability, daily capacity, fixed commitments, and overlap without reusing the solver's CP-SAT model. Tests also feed it intentionally invalid plans.

Install dependencies and run the prototype tests:

```bash
python -m pip install -r requirements-dev.txt
python -m pytest
```

This is not yet a full Part 3 evaluation: the 40-case bundle, 1,000 effort-scenario on-time simulation, and measured zero-violation results have not been produced. Automatic construction of requests from validated syllabus deliverables and student availability is pending. The Stage 4 unit suite currently passes 36 tests and 10 subtests.
