# Changelog

All notable changes to this project are documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

## [0.8.0] - 2026-12-29

**Upgrading from 0.7.1:** seven shared tools have new names (see Changed), and
the slash commands you already installed still call the old ones. After pulling,
run this from the repo and restart Claude Code. It copies the commands and
`GEMINI.md` over and leaves your MCP registration alone:

```bash
python3 -c "import install; install.install_commands()"
```

### Added

- **Background suite runs.** `castor_run_start` starts a test or suite script
  in the background, and `castor_poll` reports the verdict, the failing rows and
  a triage of the log when it ends. `castor_runs` lists the last 30 days, and a
  run survives a server restart. It is off until you turn it on in two places: a
  `.castor/run.json` in the project says which scripts may run, and
  `CASTOR_RUN_ROOTS` in the server's environment says which projects. Castor
  never kills a run. A run only counts as `passed` when it finished and printed
  a result: exit 0 with no totals and no verdict rows is `inconclusive`, and a
  killed run is `failed` or `inconclusive`. macOS and Linux only. Adds
  `/castor:run`; see `docs/run-tier.md`.
- **`castor_compare_runs`:** compares 2 to 12 suite logs row by row and says
  what regressed, what got fixed and what is flaky. No model call. Adds
  `/castor:compare`.
- **Suite log formats.** `log_format` in `.castor/run.json` tells Castor how your
  suite prints its results. pytest is built in, and other layouts take a few
  regexes. Runs, compare, triage and explain-row all read it.
- **`nim_explain_row` / `nim_explain_row_start`:** for one failing row of a suite
  log, finds the code that decided the verdict and the trial lines behind it. It
  gives you the location only. The free models were poor at judging the cause, so
  that part is left to Claude.
- **`nim_edit` (experimental, off by default).** Drafts a mechanical edit as a
  patch that Castor checks against your files. It never writes to them. Set
  `CASTOR_NIM_EDIT=1` to get the tool.
- **`scripts/usage_audit.py`:** shows where Claude Code's tokens go, from your own
  session transcripts. It prints counts only, no prompt text.
- **Claude Haiku switch (experimental).** `/castor:backend haiku` runs every
  `nim_*` tool on Claude Haiku 5.5 with a Console API key
  (`CASTOR_CLAUDE_API_KEY`), under a monthly spend cap ($5 by default); `/castor:backend nim` goes back to free
  NIM. `gemini_*` model calls are refused while Haiku is on. Adds the
  `anthropic` package.
- **Review context built by Castor.** `nim_first_pass_review` now sends the
  numbered new-file lines around every hunk and where the functions the diff
  touches are used, so the model starts with what it used to spend most of its
  steps finding, and cites real line numbers.
- **Quote-checked citations.** Review findings and scout ranges carry a short
  exact quote; Castor checks it is within 3 lines of the citation and tags it
  `[quote is at line N]` or `[quote not in file]` otherwise. The footer reports
  `quotes matched x/y`.
- **Separate step model:** `CASTOR_NIM_AGENT_STEP_MODEL` runs the agent's tool
  steps on a faster model while the agent model writes the answer.
- **`nim_usage` and local records.** Every NIM chat request is logged locally
  (model, outcome, seconds, tokens; no prompt text) and every agent run leaves a
  trace under `~/.cache/claude-castor/`; `nim_usage` summarizes them.
  `CASTOR_NIM_TRACES=0` turns both off.
- **`scripts/nim_eval.py`:** scores the agent roles against cases with known
  answers (lead precision, recall, must-catch findings, time, steps) across
  model configurations. `scripts/eval/cases.json` holds cases built from this
  repo; keep cases for private code outside the repo.
- **Background role tools:** `nim_scout_start`, `nim_first_pass_review_start`
  and `nim_triage_log_start` queue a role on the job pool (collect with
  `castor_poll`). The diff or log is checked when the job starts, so bad input
  fails at once.
- **Agent roles on `nim_agent`:** `nim_scout` (the exact lines a task needs),
  `nim_first_pass_review` (a diff read server-side from a file, a committed
  range or the working tree, refused over about 1,500 lines) and `nim_triage_log`
  (a log boiled down to its failures), plus `/castor:scout`, `/castor:first-pass`
  and `/castor:triage`. When every failing row in a log already says why it
  failed, triage answers from the log with no model call.
- **`nim_agent` / `nim_agent_start`: a read-only agent loop on NIM.** The model
  gets `grep`, `read_range` and `list_dir`, run by Castor and confined to `cwd`
  (symlinks resolved first; secrets and `.git` off limits), and investigates over
  several requests. Every `path:line` in the answer is checked against the files
  and tagged `[unverified]` when it does not exist. `CASTOR_NIM_AGENT_MODEL`
  sets its model.
- **Multiple NIM API keys.** `NVIDIA_API_KEYS` takes a comma-separated list.
  Requests rotate across keys, each key has its own rate limiter and 429
  cooldown, and a rejected key (401/402) is skipped while another remains.
  `nim_status` verifies and reports each key without printing it.
- **NVIDIA NIM backend (optional).** Offload to NVIDIA's hosted models
  (free developer tier) alongside agy, with eight new tools: `nim_prompt`,
  `nim_start`, `nim_review`, `nim_security_review`, `nim_explain_error`,
  `nim_summarize`, `nim_models`, `nim_status`, plus `/castor:nim-status`.
  NIM is a plain chat endpoint with no filesystem access, so Castor inlines
  the content it needs; for open-ended exploration agy remains the right
  tool. Configured by environment only: `NVIDIA_API_KEY` (never a tool
  argument, never logged) plus optional `CASTOR_NIM_MODEL`,
  `CASTOR_NIM_BASE_URL`, `CASTOR_NIM_RPM`, `CASTOR_NIM_CONCURRENCY`,
  `CASTOR_NIM_MAX_INPUT_CHARS`, `CASTOR_NIM_MAX_TOKENS` and
  `CASTOR_NIM_TIMEOUT`.
- **Resilient NIM client.** Client-side sliding-window rate limit and
  concurrency cap; retry with exponential backoff and jitter on 429/5xx/
  network errors (one retry on timeout), honoring `Retry-After`; a shared
  cooldown after a 429 so background jobs back off together; fail-fast
  "try again in Ns" instead of blocking Claude; and failure classification
  so auth, billing, permission, not-found and context-window errors are
  never retried and say how to fix them.
- NIM calls share the response cache, Castor-owned sessions (usable across
  backends) and the background-job pool: `nim_start` jobs are collected
  with `castor_poll` / `castor_jobs`.
- `gemini_status` reports whether NIM is configured (no network call).

### Changed

- **Breaking: the tools every backend shares are now `castor_*`.**
  `gemini_poll`, `gemini_jobs`, `gemini_reset`, `gemini_sessions`,
  `gemini_session_show`, `gemini_session_delete` and `gemini_cache_clear` became
  `castor_poll`, `castor_jobs`, `castor_reset`, `castor_sessions`,
  `castor_session_show`, `castor_session_delete` and `castor_cache_clear`. None
  of them ever needed agy. Anything that calls the old names has to change, and
  installed slash commands and `GEMINI.md` need copying over again.
- **agy and NIM no longer depend on each other.** Either one loads without the
  other, and the run tier loads without either. agy background jobs used to get
  their worker count from NIM's settings. They now have their own pool of 8.
- **dekko is now optional.** The `dekko` extra installs it, and
  `python install.py` includes that extra unless you pass `--no-dekko`. Without
  dekko the NIM agent runs without its call-graph tools and `nim_edit`'s
  `must_cover` refuses. A manual registration needs `--extra dekko` to keep it.
  The version Castor needs is not on PyPI yet, so it installs from GitHub.
- New runtime dependency: `httpx`.
- `_compact_session` / `_append_turn` accept a pluggable summarizer and
  `_run_job` a pluggable runner; agy behavior is unchanged.
- Agent roles default to `nvidia/nemotron-3.5-super-vl-120b-a12b`. On the
  eval set it matched Nemotron 3 Ultra's accuracy (same review precision on real
  diffs, full marks on scout and triage) at about 2.5 times the speed. A set
  `CASTOR_NIM_MODEL` is still followed, and `CASTOR_NIM_AGENT_MODEL` overrides
  both.
- `nim_first_pass_review` defaults to 8 steps (was 20): with Castor's context
  the model needs few lookups, and it spends every step it is given.
- The agent's answer request may wait 360 s (other requests keep
  `CASTOR_NIM_TIMEOUT`); long reviews had timed out twice at 180 s.
- A bare file name in a citation (`mansion.sh:12`) is checked against the one
  project file with that name instead of being tagged `[unverified]`.
- Plain NIM calls (`nim_prompt`, `nim_review`, `nim_summarize` and the rest)
  cap Nemotron's thinking at half of `max_tokens` (at most 6,144), so it can
  no longer spend the whole completion cap thinking and return nothing.
- The agent skips engine assets (Unity `.meta`, `.prefab`, `.fbx`, `.mat`,
  `.asset` and similar) when it walks a repo or builds its file list, and
  `list_dir` hides `.meta` files. In a Unity project they had crowded the
  code out of the file list. A path named directly is still readable.

## [0.7.1] - 2026-10-26

### Fixed

- **Sandbox tier works again on agy 1.3+.** Headless print mode now
  auto-denies every shell command it can't prompt for (allow-rules in
  `settings.json` did not match either), and one denial ends the run with
  empty output and exit code 0. All six sandboxed workflow tools
  (`gemini_index`, `gemini_find_usages`, `gemini_explain_error`,
  `gemini_summarize`, `gemini_semantic_search`, `gemini_document`) came
  back as `[No response from Antigravity]` or a raw NDJSON dump. The
  sandbox tier now passes `--sandbox --dangerously-skip-permissions`:
  commands are auto-approved, and agy's OS sandbox keeps the workspace
  read-only. Verified on agy 1.4.7 that workspace writes fail; writes
  elsewhere in the home directory and network access are not blocked.
- **Denied or empty runs return a clear error.** `_run_agy` detects the
  denial (stderr marker in text mode, `denied_actions` in stream-json) and
  returns a bracketed message pointing at `sandbox=True` / `trust=True`,
  so it is never cached or appended to a session.
- **Parsers no longer leak the NDJSON stream.** An empty `response` in the
  result event used to fall back to the whole stdout, so `raw_markdown`
  started with the `init` event. The fallback now yields the response text
  only.
- **Child processes get `stdin=DEVNULL`.** Every `subprocess.run` call
  inherited the MCP server's stdin, which is the JSON-RPC pipe from Claude
  Code.

### Changed

- Cache keys carry a version (`CACHE_KEY_VERSION = 2`), invalidating
  entries written before this fix, some of which held denied runs.
- Effort docs list agy 1.4's levels (`low|medium|high|xhigh|max`); the agy
  surface snapshot is refreshed for that and the new `--print-timeout`
  description (Castor still passes an explicit 300s).

## [0.7.0] - 2026-07-31

### Added

- **`scripts/check_agy_surface.py`** — a standalone maintenance script (not
  part of the MCP tool surface) that diffs `agy --help`'s tracked
  flags/subcommands against a checked-in snapshot
  (`scripts/agy_surface_snapshot.json`), flagging additions, removals, and
  description changes in the specific CLI surface `server.py` depends on.
  Run it before releases (see README's new "Maintainer Notes" section) —
  it exists precisely to catch drift like the 1.1.9 `--print`/workspace/
  JSON-parse regression (see `[0.4.1]`) before it silently breaks every
  real dispatch call again. Deliberately lives in a tracked directory, not
  `.dev/`, so it actually reaches a fresh clone.

### Changed

- Investigated `agy`'s `--mode plan` flag as a potential fourth access
  tier between `sandbox` and `trust`. Live-verified (agy 1.1.9) it never
  hangs in headless print mode, unlike `--mode accept-edits` (ruled out
  entirely, confirmed to hang on any shell-command request). But it also
  provides no genuine "preview" capability: without `trust` it's a silent
  no-op indistinguishable from a generic no-response error, and with
  `trust` it behaves identically to omitting `--mode` entirely. A
  restricted `mode` passthrough was built, then removed after this
  finding — the added public API surface (tool param, cache-key
  dimension) wasn't worth a capability with no observable effect. See
  `.dev/design-improvements-2026-07-31.md` item #10 for the full
  investigation trail; `_build_agy_cmd`'s docstring in `server.py` carries
  a short pointer for future maintainers.

## [0.6.0] - 2026-07-31

### Added

- **`agent` parameter** on `gemini_prompt`/`gemini_start`, threaded through
  the full dispatch chain (including the cache key) the same way
  `model`/`effort` already are. `gemini_review`, `gemini_explain_error`, and
  `gemini_security_review` (new, below) default-bind it to the matching
  built-in agy agent (`code-reviewer`, `root-cause-analyst`,
  `security-engineer`); each stays overridable via `agent=` or optable-out
  via `agent=None`. `gemini_index` intentionally does **not** default-bind
  an agent — see Changed.
- **`gemini_security_review`** — a new tool mirroring `gemini_review`'s
  diff-or-uncommitted-changes handling, but scoped to security concerns
  (injection, auth/authz, secrets, deserialization, path traversal, SSRF,
  insecure defaults) via agy's `security-engineer` agent. Complements
  `gemini_review` (correctness-focused) rather than replacing it. New
  `/castor:security-review` skill.
- **Schema-enforced JSON** for `gemini_index`/`gemini_summarize`/
  `gemini_semantic_search`, via agy's `--json-schema` + `--output-format
  stream-json` (NDJSON), replacing "ask nicely for bare JSON and scrape the
  response" with structure agy actually validates. Confirmed live against
  agy 1.1.9 that the terminal NDJSON event's discriminator is
  `event["event"] == "result"` (not `event["type"]`, as agy's own docs
  describe) with the payload nested at `event["result"]["structured_output"]`;
  also confirmed `--json-schema` requires a root **object** schema, so
  `gemini_semantic_search`'s array of hits is wrapped under a `"hits"` key
  internally (the tool's public contract — a bare JSON array — is
  unchanged). Falls back to the prior best-effort text parsing when schema
  enforcement misses, now recovering just the terminal event's plain
  response text rather than the full noisy NDJSON transcript.
- **`gemini_status`** now lists agy's available agents alongside its
  models, using the same best-effort, non-fatal pattern (each lookup fails
  independently — one missing never suppresses the other or downgrades a
  READY status). `agy changelog` was considered and deliberately excluded:
  it mutates a disk cache on every invocation, which is unacceptable in a
  diagnostics call that can be polled repeatedly.

### Changed

- **`gemini_index` does not default-bind agy's `repo-index` agent.**
  Measured live (agy 1.1.9): combined with sandboxed multi-turn exploration
  and `--json-schema` enforcement, `repo-index` tends to restate its JSON
  answer across turns, which breaks both schema enforcement and the
  plain-text fallback. `agent=None` (agy's own default agent) was
  confirmed to produce clean, schema-validated JSON reliably on the same
  repo where `repo-index` fell back to `raw_markdown`. Pass
  `agent="repo-index"` explicitly to opt back in if a future agy version
  fixes this.

## [0.5.0] - 2026-07-31

### Added

- **`gemini_agents()`** — lists agy's built-in specialized agents (calls
  `agy agents`), mirroring `gemini_models()`. Live-verified against a
  signed-in agy 1.1.9: returns a flat, task-named roster
  (`backend-architect`, `security-engineer`, `code-reviewer`,
  `root-cause-analyst`, etc.). New `/castor:agents` skill; `GEMINI.md`
  gains an "Agent Selection" section (discovery only — no tool routes to a
  specific agent yet).
- **`effort` parameter** on `gemini_prompt`/`gemini_start` (`low` / `medium`
  / `high`) — selects agy's reasoning effort independent of model choice,
  threaded through `_build_agy_cmd`/`_run_agy`/`_dispatch` the same way
  `model` already is, including the cache key (so two different `effort`
  values on the same prompt no longer collide on one cache entry).
  `GEMINI.md` gains an "Effort Selection" section.

### Fixed

- **`_cheapest_model()` returned the *most* expensive flash-tier model**
  (`gemini-3.6-flash-high`), not the cheapest. Its needle-matching scanned
  family names before effort suffixes and matched the first line of `agy
  models`' output unconditionally, silently sending every session-transcript
  compaction call to the priciest flash tier since the feature shipped.
  `_cheapest_model()` itself is fixed (prefers an explicit `-low` suffix,
  matches only the model-id token, not the display-name column) and kept as
  a fallback for future callers; the actual compaction call
  (`_summarize_text`) now uses `effort="low"` against agy's default model
  instead of relying on the heuristic at all.
- **`gemini_index` duplicated its full raw response into `raw_markdown`
  even on successful parses** — every successful call was paying roughly
  double the token cost of the single most context-hungry tool in the
  surface. `raw_markdown` is now present only in the fallback envelope on
  parse failure, matching `gemini_summarize`/`gemini_semantic_search`.

### Security

- **`--disable-slash-commands` is now always passed to agy.** Castor's
  prompts routinely inline arbitrary file/directory content; without this
  flag, inlined text starting with `/` at the start of a line could be
  misinterpreted by agy as one of its own skill invocations rather than
  inert content handed over for analysis.

## [0.4.1] - 2026-07-31

### Fixed

- **`agy --print` regression (agy 1.1.9): prompts never reached the CLI.**
  `--print` now requires its value inline in argv — there is no stdin
  fallback. Because `_build_agy_cmd` built `["agy", "--print",
  "--print-timeout", PRINT_TIMEOUT]` and `_run_agy` piped the real prompt via
  `subprocess.run(..., input=prompt)`, agy's parser swallowed the literal
  string `"--print-timeout"` as the entire prompt and narrated trying to
  explain that flag to itself instead of doing the work. Fixed: the prompt is
  now placed inline immediately after `--print`, with
  `--print-timeout={PRINT_TIMEOUT}` passed as a single `=`-joined token so it
  can't be mistaken for the prompt value. `gemini_status`'s own ad-hoc
  auth-check subprocess had the identical bug and is fixed the same way.
- **Workspace never bound in sandbox/trust calls.** agy's workspace comes
  from `--add-dir`, not the subprocess's OS-level `cwd` — every sandbox/trust
  call was silently exploring agy's own default scratch directory instead of
  the project. `cwd` is now always also passed to agy as its own `--add-dir`
  entry.
- **Valid JSON responses misreported as parse failures.** agy sometimes
  prefixes a narration line before its JSON output even when told to return
  bare JSON, so `_parse_index` / `_parse_summary` / `_parse_hits` running
  `json.loads()` on the raw response would fall into the fallback envelope.
  New `_extract_json_blob()` helper strips fences, then — if the result isn't
  already clean JSON — slices from the first `{`/`[` to the last matching
  close bracket; wired into all three parsers in place of bare
  `_strip_fences`.

## [0.4.0] - 2026-06-08

### Added

- **Three new workflow tools** — `gemini_summarize(cwd, target)` returns a
  token-lean `{summary, key_points}` of a file or directory;
  `gemini_semantic_search(cwd, query)` finds code by natural-language intent and
  returns ranked `[{path, line, reason}]` hits (≤20, distinct from the
  symbol-exact `gemini_find_usages`); `gemini_document(cwd, target)` drafts
  docstrings/docs in the project's inferred style (return-only — it never writes
  files). All are sandbox-tier, side-effect-free, and cached against the repo
  state. New `/castor:summarize`, `/castor:search`, and `/castor:document` skills.
- **Client-side sessions** — multi-turn context is now **Castor-owned**. The
  transcript is stored under `~/.cache/claude-castor/sessions/<project>/<name>.json`
  and replayed into a fresh `agy --print` call each turn. Pass `session="<name>"`
  to `gemini_prompt` (or `continue_session=True` for the default session). New
  tools `gemini_sessions`, `gemini_session_show`, and `gemini_session_delete`, plus
  a `/castor:session` skill. Sessions are project-scoped (keyed by repo-root path,
  so they survive commits and restarts), never cached, and evicted after 30 idle
  days. Replays past ~24k chars auto-compress older turns into a rolling summary
  (via a cheap model), keeping the last 3 turns verbatim.

### Changed

- **`gemini_prompt`** gains a `session` param and **drops `conversation_id`**.
  `continue_session=True` now maps to the project's default session
  (`__default__`) on the new transcript machinery, so it works across server
  restarts for the first time. A session requires `cwd`.
- **`gemini_reset`** now takes `cwd` and clears that project's default session
  (it previously cleared a global in-memory flag).

### Removed

- The agy-`--continue` / `--conversation` session path and the in-memory
  `_session_active` flag — superseded by Castor-owned transcript replay. This
  also retires the previously unverified reliance on agy emitting conversation
  state.

## [0.3.0] - 2026-06-08

### Added (continued)

- **`gemini_status` now accepts an optional `cwd` argument** — when provided,
  the response includes the last-index timestamp and git SHA for that project
  (read from the project state store populated by `gemini_index`). The response
  also always includes a `cache_size_mb` line showing the total size of all
  files under `~/.cache/claude-castor/` (response cache + project store). The
  `/castor:status` skill now passes `cwd` automatically.

### Improved

- **Castor skills now load the MCP tool schema automatically** — the manual
  `ToolSearch` pre-load step is no longer required. Each `/castor:*` skill
  opens with the exact `ToolSearch("select:…")` call for the tool it drives,
  so the first invocation succeeds in a cold session without any preamble.

### Fixed

- **Auth error messages are now consistent across all call sites.** Every
  not-signed-in response now names both the `gemini_auth` tool and the
  `! agy -p "ok"` command via a shared `AUTH_HINT` constant, replacing three
  near-duplicate strings that disagreed in wording.
- `gemini_poll` on an unknown or evicted job ID now suggests running
  `gemini_jobs` to list current jobs.

### Added

- **`/castor:index` now persists the index to project memory** — after a
  successful structured `gemini_index` response, the skill writes a compact
  `castor-index.md` to the project's Claude memory directory
  (`~/.claude/projects/<slug>/memory/`) and adds a pointer to `MEMORY.md`.
  On subsequent sessions, the skill reads the memory file and compares its
  `git_sha` against the current HEAD — if they match, the tool call is
  skipped entirely. Only a new commit invalidates the memory index (HEAD-only
  comparison, not the full working-tree fingerprint, so uncommitted edits
  during development do not cause unnecessary re-indexing). Parse-failure
  fallback responses are never written to memory.

- **`gemini_index` records `last_index` in the project state store** —
  timestamp and git SHA of the last successful index run are written to
  `~/.cache/claude-castor/projects/<hash>.json` for consumption by FR-4
  (`gemini_status` with `cwd`).

- **`gemini_index` now returns structured JSON** — the response includes
  `summary`, `entry_points`, `modules` (name → `{file, line, role}`),
  `exception_types`, `architecture`, `raw_markdown`, and `git_sha`.
  Consumers can route on individual fields (e.g. auto-populate
  `gemini_find_usages` targets from `modules`) while `raw_markdown`
  preserves the full agy response. Falls back to a minimal
  `{git_sha, raw_markdown}` envelope when the response cannot be parsed
  as JSON. Implemented by `_parse_index` (calls `_strip_fences` +
  `_validate_index_keys` + `_get_git_sha`); `INDEX_PROMPT` updated to
  request JSON output; `gemini_index` now dispatches with `raw=True` to
  avoid `SYSTEM_INSTRUCTION` interfering with JSON-only output.

- **Project-state store helpers** (`_project_key`, `_project_state_path`,
  `_load_project_state`, `_save_project_state`) under
  `~/.cache/claude-castor/projects/`. Foundation for FR-6 structured index
  output, FR-2 memory persistence, and FR-4 richer status — consumed by later
  Round-3 features. Writes are atomic (`os.replace`) to avoid corruption from
  concurrent background jobs.

---

## [0.2.0] - 2026-06-08

### Changed

- **Migrated from the retired Gemini CLI to the Antigravity CLI (`agy`).**
  Google shut down the free Gemini CLI on 2026-06-18; Antigravity is its
  successor (still powered by Gemini models, free individual tier, Google
  sign-in). The MCP tools keep their `gemini_*` names for compatibility.
  - `_run_gemini` → `_run_agy`: invokes `agy --print` (prompt piped via stdin,
    so prompt size is no longer bound by the argument-length limit),
    `--print-timeout 300s`. Agent mode now passes
    `--dangerously-skip-permissions` instead of setting
    `GEMINI_CLI_TRUST_WORKSPACE`; `add_dirs` maps to repeated `--add-dir`.
  - `SYSTEM_INSTRUCTION` now suppresses agy's print-mode noise: action
    narration ("I will read…"), the trailing "Summary of Work" section, and
    `file://` links.
  - `gemini_prompt` gains an `add_dirs` parameter for granting agy read access
    to extra directories without inlining them.
  - `gemini_status` checks `agy --version` and distinguishes NOT INSTALLED,
    NOT SIGNED IN, and READY. On READY it now also lists the available models
    (best-effort via `agy models`; omitted silently if unavailable).
  - Install/auth docs updated: `curl … install.sh | bash` instead of npm;
    `agy -p "ok"` / the new `gemini_auth` tool instead of bare `gemini` OAuth.
- `_needs_auth` hardened — case-insensitive match against several sign-in
  markers instead of one literal string, so a wording change in agy's output
  no longer silently breaks auth detection across the server.
- `_inline_directory` now lists the skipped file paths (capped, with an
  "…and N more" overflow) instead of only a count, so Claude can request
  specific dropped files in a follow-up.
- `_run_agy` argv assembly extracted into a `_build_agy_cmd` helper.
- **Slash commands renamed to the `castor:` namespace** (`/castor:status`,
  `/castor:auth`, `/castor:explore`, `/castor:research`). They now install under
  `~/.claude/commands/castor/`; the installer removes the old flat
  `castor-*.md` files from prior installs.

### Added

- `gemini_auth` tool — returns the sign-in instruction (`! agy -p "ok"`) for the
  user to run in the Claude Code prompt. An MCP tool call blocks Claude while it
  runs, so it cannot drive agy's interactive browser flow itself; the user
  completes the one-time Google consent (token persists in the system keyring).
- Persistent sessions — `gemini_prompt` gains `continue_session` (resume agy's
  prior conversation via `--continue`) and `conversation_id` (resume a specific
  conversation via `--conversation <id>`), plus a `gemini_reset` tool to drop the
  session so the next call starts fresh.
- Model selection — `gemini_prompt` gains a `model` parameter (`--model`), and a
  new `gemini_models` tool lists the models available to agy.
- Sandbox tier — `gemini_prompt` gains a `sandbox` parameter (`--sandbox`): agy
  explores under terminal restrictions without auto-approving actions. A safe
  middle ground between read-only and `trust`; `trust` takes precedence if both
  are set.
- `/castor:auth` slash command — guides first-time sign-in.
- Response caching — `gemini_prompt` gains a `use_cache` parameter (default
  `true`): an identical prompt sent against an unchanged repo returns a stored
  response instead of re-running agy. The cache key combines the assembled
  prompt, `model`, `sandbox`, and — when `cwd` is a git repo — the repo state
  (`git HEAD` + a hash of `git status --porcelain`, so any change busts it).
  Only side-effect-free calls are cached: never `trust=True`, never session
  continuations, never sandbox calls outside a git repo, never bracketed
  error/status responses. Entries live under `~/.cache/claude-castor/`
  (`$XDG_CACHE_HOME`) with a 7-day TTL. New `gemini_cache_clear` tool wipes them;
  pass `use_cache=False` to force a single fresh run.
- Workflow tools — four purpose-built wrappers over `gemini_prompt` that bake in
  the right prompt and access tier, so Claude needn't assemble them by hand. Each
  takes `cwd` and an optional `model`, is side-effect-free, and inherits caching:
  - `gemini_index(cwd)` — a compact, Claude-consumable repo map (layout, entry
    points, key modules/symbols, how they connect). Sandbox tier; the canonical
    cacheable "give me context" call.
  - `gemini_review(cwd, diff=None)` — a correctness-focused second-opinion review
    of a diff (defaults to `git diff HEAD`). Read-only; complements `/code-review`.
  - `gemini_find_usages(cwd, symbol)` — every use of a symbol, with paths and
    line references. Sandbox tier.
  - `gemini_explain_error(cwd, error)` — ranked root-cause hypotheses for an error
    or stack trace, with the files to check. Sandbox tier.
  - The `gemini_prompt` run/cache/session core was extracted into a shared
    `_dispatch` helper that all of these (and `gemini_prompt`) route through, so
    caching and session bookkeeping behave identically everywhere.
- Slash commands for the workflow tools: `/castor:index`, `/castor:review`,
  `/castor:usages <symbol>`, and `/castor:explain <error>`. Auto-installed by the
  existing `commands/castor/*.md` glob; `/castor:explore` is unchanged (deep
  trust-mode exploration remains distinct from the compact `gemini_index` map).
- Async background jobs — three tools for non-blocking and fan-out work:
  - `gemini_start(prompt, …)` runs an agy prompt off-thread and returns a job id
    immediately. Takes the same arguments as `gemini_prompt` except the session
    ones: background jobs are fresh-only (concurrent jobs would race on the shared
    session state), so they never accept `continue_session`/`conversation_id` and
    never mutate it.
  - `gemini_poll(job_id)` returns `running` (with elapsed seconds), the response
    when done, or a bracketed message on error/unknown id.
  - `gemini_jobs()` lists outstanding jobs with status and age.
  - Backed by a bounded `ThreadPoolExecutor` (4 workers, so a fan-out cannot spawn
    unlimited agy processes) and an in-memory job table capped at 50 (oldest
    finished jobs evicted on the next start; a running job is never evicted). Jobs
    do not survive a server restart. `_dispatch` gained a `track_session` flag so
    the background path reuses the same run/cache logic without touching sessions.

### Carried over (prior unreleased work)

- `gemini_prompt` rejects `trust=True` calls that omit `cwd`.
- File inlining reads each file once; size check precedes the read.
- `ruff check` / `ruff format --check` pass clean.

## [0.1.0] - 2026-05-28

### Added

- Initial release of **Claude Castor**, a Gemini MCP server for Claude Code.
- `gemini_prompt` tool — sends a constructed prompt to the `@google/gemini-cli`
  subprocess and returns the response. Supports inlining `files` and a
  `directory` (with `.gitignore` awareness, binary detection, and 100 KB/file
  and 800 KB-total caps), a `raw` mode, and a `trust` agent mode that grants
  Gemini filesystem access via `GEMINI_CLI_TRUST_WORKSPACE`.
- `gemini_status` tool — verifies the `gemini` CLI is installed and
  authenticated.
- `gemini_setup` tool — returns step-by-step Google OAuth setup instructions.
- `cwd` parameter on `gemini_prompt` to root Gemini's filesystem access in the
  correct project directory during agent mode.
- `install.py` installer — registers the MCP server with `claude mcp add` and
  copies the slash commands and `GEMINI.md` into `~/.claude/`.
- Slash commands: `/castor-explore`, `/castor-research`, `/castor-status`.
- `GEMINI.md` prompting guide and project documentation.

[Unreleased]: https://github.com/aahlijia/claude-castor/compare/v0.1.0...HEAD
[0.1.0]: https://github.com/aahlijia/claude-castor/releases/tag/v0.1.0
