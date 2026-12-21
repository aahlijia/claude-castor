# Antigravity Prompting Guide

This file contains instructions for how to use the `gemini_prompt` tool effectively.
The tool drives the Antigravity CLI (`agy`); read this before making any calls.

---

## When to Use Antigravity

Reach for `gemini_prompt` when the task would consume significant Claude context or
requires broad exploration:

- Reading, indexing, or summarizing large files or entire codebases
- Cross-file analysis (e.g. "how is X used across the project?")
- Exploratory questions about an unfamiliar codebase
- Summarizing documentation, specs, or long outputs
- Any task where you would otherwise need to read many files sequentially

Do **not** use it for:
- Tasks you can answer directly from what you already know
- Simple, single-file edits where you already have the file contents
- Final implementation decisions — agy provides research context, not ground truth

---

## How to Construct the Prompt

Always lead with task context before the actual ask. agy has no memory of your
conversation with the user, so the prompt must be self-contained.

**Template:**

```
Context: [1-2 sentences on what you are working on and where you are in the task]
Goal: [specific, concrete ask — what you need Gemini to find, summarize, or explain]

[the request in full]
```

**Example — good:**
```
Context: I am implementing a new authentication middleware for a Node.js API. I need to
understand how the existing session handling works before modifying it.
Goal: Summarize how sessions are created, stored, and validated across the codebase.
Identify the key files, functions, and any non-obvious dependencies.
```

**Example — bad:**
```
How does auth work?
```

The good version gives agy what it needs to return a targeted, useful response.
The bad version produces a generic answer that may not apply to this project.

---

## Including Task Context

Always include at least:
- What feature or fix you are working on
- What step you are currently on (e.g. "I have already written the handler, now I need
  to understand how errors are propagated upstream")
- What kind of output you need (summary, list of symbols, specific answer, etc.)

You do not need to include full conversation history — just the relevant current state.

---

## Files and Directories

Prefer rooting agy at the project via `cwd` and letting it explore — that is exactly
the kind of work it is for. Only pass `files` or `directory` to inline content when
the **user explicitly mentioned** specific paths. Do not scan the filesystem to find
"relevant" files on the user's behalf.

If the user says "look at `src/`" or "check `utils.py`", pass those paths.
If the user says "explore the project" without specifying, use `trust=True` with `cwd`
set and let agy explore on its own. Use `add_dirs` to grant read access to extra
directories without inlining them.

---

## Interpreting Responses

- Treat agy's output as research context, not ground truth
- Verify specific claims (line numbers, function signatures) before acting on them —
  agy can hallucinate details
- If agy's response is vague or incomplete, call `gemini_prompt` again with a more
  targeted follow-up prompt
- Use `raw=True` only when the user explicitly asks for unfiltered output

---

## Access Tiers

`gemini_prompt` runs at one of three access levels. They are mutually exclusive —
`trust` wins over `sandbox` if both are set.

| Tier | Flag | What agy can do |
|---|---|---|
| read-only (default) | — | Answers from inlined content; can read files, but any shell command is auto-denied and the call returns an error |
| sandbox | `sandbox=True` | Explores and runs read commands (auto-approved) inside agy's OS sandbox; the workspace stays read-only |
| trust | `trust=True` | Full agent mode (`--dangerously-skip-permissions`); explores, greps, follows imports, and auto-approves all tool actions |

`sandbox=True` is the middle ground: agy actively explores (so you get
agent-quality results) and cannot modify the project. It can still write outside
the workspace and reach the network. Prefer it over `trust` unless the task needs
agy to write project files.

**Prerequisites for sandbox and trust:**
- `cwd` is **required** for `trust=True` — pass the absolute project path so agy's
  workspace is rooted correctly. The call errors without it. Pass `cwd` for `sandbox`
  too so agy is rooted in the right project.
- The user must be signed in to Antigravity. If `gemini_status` reports NOT SIGNED IN,
  call the `gemini_auth` tool (it returns the `! agy -p "ok"` sign-in instruction).

Use `trust=True` when:
- The user explicitly asks for deep research or full codebase exploration
- The task requires following chains of imports or cross-file symbol resolution
- Pre-loading files would be insufficient or impractical
- The work needs agy to write files or run commands (otherwise prefer `sandbox=True`)

---

## Sessions

By default every `gemini_prompt` call is **cold** — agy re-explores the codebase from
scratch. For multi-step work against the same project, pass a `session` name (e.g.
`session="refactor-auth"`), or `continue_session=True` for the project's default
session. Sessions are **Castor-owned**: the transcript is stored on disk and replayed
into a fresh `agy --print` call each turn (agy's own `--continue` is not used), so a
session is project-scoped and survives restarts.

- Sessions require `cwd` (they are keyed by the project root path).
- The **first** call with a given `session` starts fresh and establishes it;
  **subsequent** calls with the same name replay the accumulated transcript.
- Long transcripts auto-compress: once a replay exceeds the budget, older turns are
  folded into a rolling summary and the last few are kept verbatim — you don't manage
  this.
- Call `castor_reset(cwd)` to clear the **default** session at a task boundary.
  For named sessions, use `castor_session_delete(cwd, name)`; list with
  `castor_sessions(cwd)` and inspect with `castor_session_show(cwd, name)`.

Pattern: run a broad `/castor:explore` first, then follow up with narrower
`session="…"` prompts that build on what agy already learned.

---

## Model Selection

`gemini_prompt` accepts a `model` argument to pick which agy model runs the prompt.
Leave it unset to use agy's default. Call `gemini_models` to see the available names.

- A faster/cheaper model is fine for light summarization or indexing.
- A stronger model is worth it for deep cross-file reasoning or tricky analysis.

Only set `model` when the user asks for a specific one or the task clearly warrants
trading speed for capability — otherwise the default is fine.

---

## Effort Selection

`gemini_prompt` also accepts an `effort` argument (`low` / `medium` / `high`) to
pick how much reasoning effort agy's model applies to the prompt, independent of
which model is selected. Leave it unset to use agy's own default.

- `low` is a good fit for cheap/fast passes — light summarization, quick lookups,
  anything where depth doesn't matter.
- `medium`/`high` are worth it when the task needs deeper reasoning, at the cost
  of more time and quota.

Only set `effort` when the task clearly calls for trading depth for speed (or vice
versa) — otherwise the default is fine. Note: if `effort` is set on a model that
doesn't support reasoning effort, agy fails loudly (non-zero exit) rather than
silently ignoring the flag.

---

## Agent Selection

Call `gemini_agents` to list agy's built-in specialized agents (e.g.
`backend-architect`, `security-engineer`, `code-reviewer`, `root-cause-analyst`).
`gemini_prompt` and `gemini_start` accept an `agent` argument to route the
prompt to one of these — pass the name straight through, no validation is
done client-side (an unknown name is rejected by agy itself).

Two workflow tools already default-bind the agent that matches their task,
so you get it for free: `gemini_review` → `code-reviewer`,
`gemini_explain_error` → `root-cause-analyst`. `gemini_security_review`
(below) defaults to `security-engineer`. Each still takes an `agent`
override — pass a different name to try another agent, or `agent=None` to
fall back to agy's own default agent.

`gemini_index` does **not** default-bind an agent — agy's purpose-built
`repo-index` agent was tried and measured less reliable (agy 1.1.9):
combined with sandboxed multi-turn exploration and `--json-schema`
enforcement, it tends to restate its JSON answer across turns, breaking
both schema enforcement and the plain-text fallback. Pass
`agent="repo-index"` explicitly to opt in if a future agy version fixes
this.

---

## Workflow Tools

For common shapes, prefer a purpose-built tool over assembling a raw
`gemini_prompt` — they bake in the right prompt and access tier, and they inherit
caching. Each takes a `cwd` (project root) and an optional `model`.

| Tool | Use when | Tier |
|---|---|---|
| `gemini_index(cwd)` | You need a map of an unfamiliar codebase before deeper work | sandbox, schema-enforced JSON |
| `gemini_review(cwd, diff=None)` | You want a free second opinion on a diff (defaults to `git diff HEAD`) | read-only, agent `code-reviewer` |
| `gemini_security_review(cwd, diff=None)` | You want a free security-focused pass on a diff (defaults to `git diff HEAD`) | read-only, agent `security-engineer` |
| `gemini_find_usages(cwd, symbol)` | "Where/how is X used across the project?" | sandbox |
| `gemini_explain_error(cwd, error)` | You have a stack trace and want root-cause hypotheses | sandbox, agent `root-cause-analyst` |

Notes:
- `gemini_index` is the canonical first call on a new codebase — run it once and
  build on the result (it is cached against the repo state in a git repo).
- `gemini_review` complements your own `/code-review`; it is a cheap extra pass,
  not a replacement, and costs no Claude context. `gemini_security_review`
  complements `gemini_review` the same way — correctness vs. security are
  separate passes; run both for full coverage.
- `gemini_index`, `gemini_summarize`, and `gemini_semantic_search` enforce
  their JSON shape via agy's `--json-schema` (structured output agy validates,
  not just a prompt request) rather than parsing prose best-effort. This is
  informational only — it doesn't change how you call these tools or what
  they return; a schema-enforcement miss still falls back to the same
  best-effort parsing as before.
- These cover the frequent cases. For anything else, construct a `gemini_prompt`.

---

## Background Jobs

`gemini_prompt` blocks until agy responds — fine for a quick ask, but a long
exploration ties you up for the full timeout. For those, run the work in the
background:

- `gemini_start(prompt, …)` returns a job id immediately and runs agy off-thread.
- Do other useful work, then `castor_poll(job_id)` to collect the result (it
  returns `running` with elapsed time until the job finishes).
- `castor_jobs()` lists outstanding jobs.

When to reach for it:
- A single long/deep exploration where you have other things to do meanwhile.
- **Fan-out**: start several `gemini_start` jobs across different subtrees or
  questions, then poll them and synthesize — far faster than serial calls.

Rules:
- `gemini_start` is **fresh-only**: it takes no `session` / `continue_session`.
  For stateful multi-turn work, stay on `gemini_prompt` with a `session` name.
- It accepts the same other args as `gemini_prompt` (`trust`, `cwd`, `sandbox`,
  `model`, `files`, `directory`, `use_cache`). A cache hit finishes instantly.
- Don't poll in a tight loop — do real work between polls. Jobs are in-memory, so
  a server restart forgets them.

---

## Caching

Identical prompts against an unchanged codebase reuse a stored response instead
of re-running agy — instant and free. This happens automatically; you do not need
to manage it. The cache key covers the full assembled prompt, the `model`, the
`sandbox` flag, and the repo state (`git HEAD` + working-tree hash) when `cwd` is
a git repo.

What is **not** cached:

- `trust=True` calls — they may write files or run commands, so they always re-run.
- Session calls (`session` / `continue_session`) — stateful; stored separately.
- `sandbox=True` calls outside a git repo — the code's freshness can't be proven.
- Error/status responses (bracketed output).

Implications for how you call the tool:

- Re-asking the same question mid-task is cheap — don't contort prompts to avoid
  "repeating" yourself; an identical prompt is a feature (a free hit).
- If you genuinely need agy to re-run despite an identical prompt (e.g. you
  suspect a non-deterministic explore answer), pass `use_cache=False`.
- A cached explore answer is "a prior good answer for this question against this
  code," not a guarantee of bit-identical regeneration. Inline-only calls are
  fully deterministic from their input.
- Call `castor_cache_clear` only when the user changes agy's config/default model
  or wants to reclaim disk — not as part of normal flow.

---

## NVIDIA NIM (optional second backend)

If `gemini_status` shows `nvidia_nim: key set`, the `nim_*` tools can offload to
NVIDIA's hosted models as well. Load their schemas with `ToolSearch` first.

The user can switch the `nim_*` tools to Claude Haiku 5.5 with
`/castor:backend haiku`. You call them the same way, but they then cost money,
`gemini_*` calls are refused, and `model` must be left out. `nim_status` says
which backend is active. Never flip the switch yourself.

**NIM is not an agent.** It cannot read the repo, run commands, or follow
imports — it only sees what you inline (`files`, `directory`, a diff, or text in
the prompt). So pick the backend by the shape of the task:

| Task | Use |
|---|---|
| Explore, index, trace usages, search by intent | agy (`gemini_*` with `cwd`) |
| Review / security-review a diff | either; both for two independent opinions |
| Explain an error where you can name the source files | `nim_explain_error` with `files` |
| Summarize a file or directory that fits the inline budget | `nim_summarize` |
| agy is rate-limited or unavailable | `nim_prompt` with the content inlined |
| Compare two models on one question | `gemini_start` + `nim_start`, then `castor_poll` both |

**Agent mode (`nim_agent`) changes this.** `nim_agent`, `nim_agent_start` and
the tools below give NIM read-only tools run by Castor and confined to `cwd`:
`grep`, `read_range` and `list_dir`, plus dekko's call-graph tools (`callers`,
`symbol`, `outline`, `context`, `search`, `trace`) when dekko is installed. NIM
can read the repo on its own but never writes to it. Prefer them over reading
files yourself when the answer is a short list and the reading is bulk:

| Task | Use |
|---|---|
| Find the lines a task or brief needs | `nim_scout` (`/castor:scout`) |
| Reduce a long log to its failures | `nim_triage_log` (`/castor:triage`) |
| Find the code that decides a FAIL or NOT ASSESSED row of a playtest log (see below) | `nim_explain_row` |
| Mechanical edit across files (off unless `CASTOR_NIM_EDIT=1`, see below) | `nim_edit` |
| Anything else that is read-only investigation | `nim_agent` / `nim_agent_start` |

`nim_edit` uses the same read-only tools, records each edit with
`propose_edit`, and Castor turns them into a checked patch; it never writes
project files. It is off unless the server runs with `CASTOR_NIM_EDIT=1`: its
stage 1 gate has not passed (run 6 on 2026-11-04 returned two patches with a
whitespace mistake out of 33) and its live pilot has not run. Read the
returned diff in full before `git apply <patch>`, and log each use in
`.memories/nim-edit-pilot.md`.

**`nim_first_pass_review` (`/castor:first-pass`) is weak; don't build on it.**
In a five-review pilot on a Unity project (2026-11-02), 5 of its 25 leads held
up, all of them repeats of what the Claude review found, 12 were wrong, and it
caught none of the three known findings (it called one real bug correct). Use
it at most as an occasional extra on a small diff, never as a step a review or
pipeline waits on, and never in place of reading the diff yourself.

Keep the judgment calls (rulings, design, the final review) for yourself. Each
agent step is one NIM request, so prefer a handful of focused tasks to one huge
one, and use `nim_agent_start` (or a role's `_start` variant, such as
`nim_triage_log_start`) to fan out or to keep working while it runs. Every
`path:line` is checked; one tagged `[unverified]` is a hallucination, so
discard it. Findings and scout ranges also quote the code; Castor tags a
quote that isn't at the cited line `[quote is at line N]` or
`[quote not in file]`, so treat those leads as wrong or mislocated. A
matched quote proves the location, not the claim.

**Scout can hand back the text.** `nim_scout` (and its `_start`) takes
`text`. Use `text="inline"` when you will use the ranges yourself: the
numbered lines follow the bullets, so you don't spend a turn opening each
range. Castor copies the text from disk after the checks, so it is exact:
edit from it, and re-read a range only if an Edit fails to match. It is what
a scout judged relevant, not everything the task touches. A range that failed
a check or did not fit `text_tokens` (default 6000) stays a pointer, and the
`[text: ...]` line counts those. A heading that says "quote found at line N
instead" marks a range whose quote the check found elsewhere: look at line N
if the range seems off.

`text="file"` writes the same text to a pack under `.castor/packs/` and names
it in a `[pack: ...]` line, but don't build a brief for another agent around
one. On 2026-11-13, packs for the 20 newest NQC implementer tasks held a
third of the files those implementers read before their first edit (scout
cited about 3 files a task; they read about 6), so a pack mostly costs the
reader a turn and about 6k tokens of context. In a brief, cite the ranges you
already know as `path:start-end` instead.

`nim_triage_log` (and its `_start`) takes `format="json"` for a program that
consumes the result. Castor parses the model's usual answer, so the model is
never asked for JSON. You get `verdict`, `totals`, `rows` (the log's FAIL and
NOT ASSESSED rows, read by Castor from the log, not the model), `failures`
(each with its `row`, `log_line`, `line_exists`, `what` and a checked cause:
`cause_hint`, `cause_shown`, `cause_source`, `cause_line`), `markers` and
`agent` stats. Errors are objects with `error` set to `rate_limited` (with
`retry_after_s`), `failed` or `bad_input`. `verdict` is the one the answer
states (a labelled "Verdict: ..." first, then a line that is only a verdict)
and null when it states none clearly; `totals` is counted from the log, so
it wins when the two disagree. There is no confidence or owner
field: a self-rated number is not calibrated, and triage reads no code, so it
cannot say whose bug it is.

Triage answers from the log's own rows when it can. When every FAIL or NOT
ASSESSED row states a whole reason and nothing else in the log is a failure
marker, Castor returns those rows at once and makes no NIM request. Each
`failures` item then has `what` set to the row's status and name and
`cause_source` "row", `agent.steps` is 0 and `verdict` is null (take it from
`totals`); the text form states the verdict the totals give and ends with a
`[castor: ...]` line. Measured on NQC's guns logs (2026-11-13): this covers
176 of the 180 logs with a failing row. On a sample of 35 of them the agent
returned the row's own reason for 72 of 78 rows, kept no cause for 4 and
cited a trial line for 2 (both a "timed out" line just above the row), at a
median of 21 s a log. Pass `deep=True` when a row's reason is a dump of state
and its trial lines may say more; a `question` always asks the agent, and
`CASTOR_NIM_TRIAGE_DEEP=1` on the server turns the shortcut off.

Triage causes are bound to the log. The agent must answer `line N: <text
copied from line N>`, and Castor keeps the cause only when that text is on
line N and is either the row's stated reason (the words after its name, not
its name or the `| at:` location: `cause_source` "row") or a different line
(`cause_source` "log"). Anything else becomes `cause_hint` "" with
`cause_shown` false, and text mode prints "cause not shown". A reason the log
cut off with "..." (pytest clips its summary to `AssertionEr...`) is not a
stated reason, so the cause must be the line that shows the whole error. An
item that cites the totals line is left out of `failures`. So `cause_hint`
is always the log's own words, never the model's. A "row" cause only repeats
the row's detail; a "log" cause proves where the text is, not that it
explains the failure, so read that line before acting on it. `line_exists`
only says the cited line number is in the log. The verdict table reprinted at
the end of a log is not a repeat and not a marker hit. A pytest log is read
the same way: a failure is one row, at its `FAILED path::test` summary line,
the agent is shown that test's part of the FAILURES output under it, and the
`-v` progress line (`path::test FAILED [ 50%]`) folds into the row and is not
a marker hit. When two items name one row, the one with a backed cause stays.

`nim_explain_row` (and its `_start`) is a locator: it finds the code that
decides a row, and you decide whether the harness or the game is wrong.
The free models could not read harness against game (Super right on 6 of
32 decidable runs, Ultra on 8, mostly "game" on harness faults), so the
tool no longer asks them to. Its site gate passed: on 21 NQC cases, Super
named the verdict code within 3 lines on 18 and 19 of 21 over two runs,
with no errors. When it says "not found" or cites code that does not
decide the row, find the `verdict`/`check` call yourself. Give it the log and a row name (or a piece
of one); Castor finds the row and hands the agent the verdict line, the
trial lines and the script name, and the agent answers four lines: Row,
Verdict code (`path:line`, or "not found"), Precondition (what `PRE_OK`
tests, or "plain verdict") and Trial lines (at most 6). Then read the cited
code and lines yourself. A PASS row, or a name that matches none or several
rows, is an input error. Logs written before NQC stamped rows work too;
there a name over 34 characters needs its exact name.
`format="json"` returns the same fields parsed by Castor, with `row` and
`verdict` from the row Castor found, and `verified` and `quote_ok` from the
citation checks. The prompt tells the agent to use dekko, but in the first
gate it called a dekko tool in 1 of 24 runs (grep and read_range did the
work).

**Models.** Every `nim_*` tool defaults to Nemotron 3.5 Super
(`nvidia/nemotron-3.5-super-vl-120b-a12b`); `CASTOR_NIM_MODEL` and
`CASTOR_NIM_AGENT_MODEL` override it. The other model worth passing is
Nemotron 3 Ultra (`nvidia/nemotron-3-ultra-550b-a55b`):

| Tool | Default | Pass Ultra when |
|---|---|---|
| `nim_prompt`, `nim_review`, `nim_security_review` | 3.5 Super | not as a fallback: on 2026-11-03 Ultra was rate-limited on 252 of 326 requests (Super ran 556 requests without a 429 in the same hour, 09:00; Super was itself rate-limited later that day, 158 times at 12:04-12:07; whether Ultra has a separate limit is unconfirmed). For a slow or limited Super, use the `_start` job form, which waits up to `CASTOR_NIM_JOB_MAX_WAIT` |
| `nim_explain_error` | 3.5 Super | not as a fallback (see above); Super found every known cause in the eval, Ultra missed one secondary point |
| `nim_summarize` | 3.5 Super | not as a fallback (see above); Ultra dropped must-have key points on 2 of 3 docs |
| `nim_agent`, `nim_scout`, `nim_first_pass_review`, `nim_triage_log` | 3.5 Super | never: Ultra scored the same, spends every step it is given, and is about 2.5x slower |

Rules of thumb:

- **Privacy first.** Inlined content goes to a third party (NVIDIA). Don't send
  secrets or anything the user hasn't cleared. Prefer agy when unsure.
- **Respect the budget.** Prompts over `CASTOR_NIM_MAX_INPUT_CHARS` (default
  300,000 chars) are rejected before any request; inline less or use agy.
- Responses are research context, like agy's — verify specific claims.
- Run `nim_models` (with a `query`) before passing `model`; ids change. Omit
  `model` to use the configured default.
- A "try again in Ns" or rate-limited error means NIM's free tier is saturated:
  fall back to agy or wait; don't retry in a loop.
- Sessions are shared across backends (same `session` name, needs `cwd`).

---

## Runs (`castor_run_start`)

Use `castor_run_start` for a long suite command (a playtest suite, a
nightly check) instead of a subagent or a shell that waits on it: Castor
watches the run, and `castor_poll("run-...")` returns progress, then the
verdict, failing rows, the verdict table, flags and a triage of the log.
It is not a shell. The project must commit `.castor/run.json` naming the
scripts it allows, and the user must list the root in `CASTOR_RUN_ROOTS`;
without both it refuses, and the refusal says which key is missing.

- Pass the script and its arguments as list items; nothing is parsed by a
  shell.
- Set `expect_minutes` honestly: past it plus the config's grace, the
  config's overdue command runs once (a dialog check, say) and the run
  keeps going.
- Pass `env={"ROWS": "f11"}` to set variables for one run (a row filter,
  say). Only names the project lists in `env_allow` are accepted; a
  refusal names the allowed ones.
- Castor never kills a run. `stopped` (a stop flag) and `gave_up`
  (`max_hours`) mean Castor stopped watching; the result gives the `pid`
  and the decision is yours.
- `castor_runs` lists the runs on record; poll the ids you still need.

`castor_compare_runs` puts two or more suite logs side by side (`/castor:compare`):
it says which rows regressed, which are flaky, which keep failing, and shows
the trial lines that changed. A row first seen in a later run is `new`, not
`missing`. Pass `same_code=True` when no fix landed
between the runs, so a row that both passed and failed counts as flaky.
No model reads the table: whether a flaky row is the harness or the game is
your call, from the trial lines and the code.

---

## Quick Reference

| Situation | What to do |
|---|---|
| Need to understand a large codebase | `gemini_index` with `cwd` |
| Need to understand a large codebase (deep/custom) | `gemini_prompt` with `trust=True` + `cwd` |
| Review a diff for free | `gemini_review` with `cwd` |
| Security-review a diff for free | `gemini_security_review` with `cwd` |
| Trace a symbol's usages | `gemini_find_usages` with `cwd` + `symbol` |
| Find code by intent (no exact name) | `gemini_semantic_search` with `cwd` + `query` |
| Summarize a large file/dir | `gemini_summarize` with `cwd` + `target` |
| Draft docs for a symbol/file | `gemini_document` with `cwd` + `target` |
| Diagnose an error/stack trace | `gemini_explain_error` with `cwd` + `error` |
| User mentions a specific file | `gemini_prompt` with that file in `files` |
| User says "explore the project" | `gemini_prompt` with `trust=True` + `cwd`, no files |
| Need raw output | `gemini_prompt` with `raw=True` |
| Explore safely (project stays read-only) | `gemini_prompt` with `sandbox=True` + `cwd` |
| Follow-up on the same codebase | `gemini_prompt` with `session="…"` (+ `cwd`) |
| Long job — keep working meanwhile | `gemini_start`, then `castor_poll` |
| Fan-out across subtrees | several `gemini_start`, then poll each |
| Check on background jobs | `castor_jobs` |
| Clear the default session | `castor_reset` with `cwd` |
| Force a fresh run (skip cache) | `gemini_prompt` with `use_cache=False` |
| Second opinion on a diff from another model | `nim_review` / `nim_security_review` with `cwd` |
| Offload inline-able work to NVIDIA NIM | `nim_prompt` with `files` |
| Check NIM setup | `nim_status` |
| Clear all cached responses | `castor_cache_clear` |
| Pick a specific model | `gemini_prompt` with `model=...` |
| See available models | `gemini_models` |
| agy CLI not working | `gemini_status` |
| User needs to sign in | `gemini_auth` |
| User needs setup instructions | `gemini_setup` |
