# ISSUES

Local markdown issues are provided at the start of context. Parse them to understand available work.

You will work on AFK-ready issues only. In this repo, AFK-ready means the issue file has `Status: ready-for-agent` near the top.

Do not work on HITL issues. Treat these labels as HITL or not-AFK:

- `ready-for-human`
- `needs-info`
- `needs-triage`
- `wontfix`

If all AFK tasks are complete, output `<promise>NO MORE TASKS</promise>`.

# TASK SELECTION

Pick the next task. Prioritize tasks in this order:

1. Critical bugfixes
2. Development infrastructure

Getting development infrastructure like tests, local scripts, and build tooling ready is an important precursor to building features.

3. Tracer bullets for new features

Tracer bullets are small slices of functionality that go through all layers of the system, allowing you to test and validate your approach early. This helps identify potential issues and ensures the overall architecture is sound before investing significant time in development.

TL;DR - build a tiny, end-to-end slice of the feature first, then expand it out.

4. Polish and quick wins
5. Refactors

# EXPLORATION

Explore the repo.

# IMPLEMENTATION

Use the `tdd` skill to complete the task.

# FEEDBACK LOOPS

Before committing, run the feedback loops:

- `pytest` to run the tests
- `mypy .` or `pyright` to run the type checker
- `ruff check .` to run linting
- `ruff format --check .` to verify formatting

# THE ISSUE

If the task is complete, update the local issue file:

1. Change `Status: ready-for-agent` to `Status: ready-for-human` if human review is needed.
2. Change `Status: ready-for-agent` to `Status: done` only if the issue is fully done and no review or follow-up is needed.
3. Append a `## Comments` entry with summary, tests run, files changed, and follow-up notes.

If the task is not complete, leave or change status appropriately and append a `## Comments` entry with what was done, what remains, and the blocker.

# FINAL RULES

ONLY WORK ON A SINGLE TASK.
