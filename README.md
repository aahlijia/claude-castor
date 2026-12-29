<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/logo.svg">
    <source media="(prefers-color-scheme: light)" srcset="assets/logo-light.svg">
    <img alt="Claude Castor" src="assets/logo.svg" width="480">
  </picture>
</p>

<p align="center">
  <a href="https://github.com/aahlijia/claude-castor/stargazers"><img alt="GitHub stars" src="https://img.shields.io/github/stars/aahlijia/claude-castor?style=flat&color=7CE8FF"></a>
  <a href="https://github.com/aahlijia/claude-castor/releases"><img alt="Latest release" src="https://img.shields.io/github/v/release/aahlijia/claude-castor?color=7CE8FF"></a>
  <a href="LICENSE"><img alt="License: MIT" src="https://img.shields.io/badge/license-MIT-7CE8FF"></a>
  <img alt="Python 3.10+" src="https://img.shields.io/badge/python-3.10%2B-7CE8FF">
</p>

> An Antigravity MCP for Claude Code.

Offloads large-context work (file exploration, indexing, summarization, deep
research) to Google's free [Antigravity CLI](https://antigravity.google)
(`agy`), the terminal coding agent powered by Gemini models. Claude
orchestrates and reasons; Antigravity handles the heavy lifting.

No API key required. Uses Google sign-in (free individual tier). Optionally
add [NVIDIA NIM](docs/nim.md)'s free hosted models as a
second offload target (needs a free NVIDIA API key).

If Claude Castor saves you tokens or time, consider starring the repo, it
helps other Claude Code users find it.

> **Note:** Antigravity CLI replaces the retired Gemini CLI (shut down
> June 18, 2026). The Antigravity tools keep their `gemini_*` names for
> compatibility, but they now drive the `agy` binary.

---

## How It Works

1. Claude recognizes a task that would benefit from a large context window
2. Claude constructs a context-rich prompt describing the task and what it needs
3. Claude calls `gemini_prompt` via the MCP bridge
4. The server passes the prompt inline to the `agy --print` CLI as a subprocess
5. agy's response comes back as a tool result Claude uses to continue the task

In **agent mode** (`trust=True`), agy auto-approves tool actions
(`--dangerously-skip-permissions`) and, rooted at `cwd`, actively explores the
project on its own (navigating files, grepping for patterns, following
imports) rather than working from pre-loaded context.

---

## Prerequisites

- Python 3.10+
- [uv](https://docs.astral.sh/uv/)
- [Claude Code](https://claude.ai/code)

---

## Installation

### 1. Install the Antigravity CLI

```bash
curl -fsSL https://antigravity.google/cli/install.sh | bash
```

Verify with `agy --version`.

### 2. Sign in with Google

Run `/castor:auth` (or call the `gemini_auth` tool) for guided sign-in. It hands
you the command to run. Sign-in is interactive, so you run it yourself in the
Claude Code prompt or a terminal:

```bash
agy -p "ok"
```

Complete the Google consent in your browser. One-time step. The token is
stored in the system keyring.

### 3. Clone the repo

```bash
git clone https://github.com/aahlijia/claude-castor
cd claude-castor
```

### 4. Run the installer

```bash
python install.py
```

This registers the MCP server with Claude Code and installs the slash commands
globally. Works on macOS, Linux, and Windows.

It also pulls in dekko, the code map behind the NIM agent's call-graph tools. Only
using Antigravity? Run `python install.py --no-dekko` and skip that download.

### 5. Restart Claude Code

Then run `/castor:status` to confirm everything is wired up.

---

## Claude Desktop App

To use Claude Castor in the Claude desktop app, edit the config file at
`~/Library/Application Support/Claude/claude_desktop_config.json` and add an
entry under `mcpServers`:

```json
{
  "mcpServers": {
    "claude-castor": {
      "command": "/absolute/path/to/uv",
      "args": [
        "run",
        "--directory",
        "/absolute/path/to/claude-castor",
        "server.py"
      ]
    }
  }
}
```

Get your `uv` path with `which uv`. Restart the desktop app after saving. To give
the NIM agent its call-graph tools, add `"--extra", "dekko",` right after `"run",`.

If you already signed in to Antigravity for Claude Code, authentication carries
over via the system keyring, so no extra steps are needed.

---

## Slash Commands

| Command | Description |
|---|---|
| `/castor:status` | Check Antigravity CLI installation and sign-in |
| `/castor:nim-status` | Check the optional NVIDIA NIM backend (key, model, limits) |
| `/castor:backend [haiku\|nim]` | Experimental: switch the `nim_*` tools between paid Claude Haiku 5.5 and free NIM ([setup](docs/nim.md#claude-haiku-switch)) |
| `/castor:agents` | List agy's built-in specialized agents |
| `/castor:auth` | Sign in to the Antigravity CLI |
| `/castor:explore` | Full codebase exploration in agent mode |
| `/castor:research <topic>` | Deep-dive on a symbol, feature, or file |
| `/castor:index` | Compact, reusable map of the current codebase |
| `/castor:review` | Free second-opinion review of your uncommitted changes |
| `/castor:security-review` | Free security-focused review of your uncommitted changes |
| `/castor:usages <symbol>` | Trace where and how a symbol is used |
| `/castor:explain <error>` | Diagnose an error or stack trace against the codebase |
| `/castor:summarize <path>` | Token-lean summary of a large file or directory |
| `/castor:search <query>` | Find code by natural-language intent |
| `/castor:document <target>` | Draft docstrings/docs in the project's style |
| `/castor:session [list\|show\|delete]` | Inspect and manage conversation sessions |
| `/castor:scout <question>` | Find the exact lines a task needs (NIM) |
| `/castor:first-pass` | Free first review of a diff by an agent that reads the code around it (NIM) |
| `/castor:triage <log>` | Boil a long log down to its failures (NIM) |
| `/castor:run <script>` | Run a test suite in the background and get its report ([setup](#background-test-runs)) |
| `/castor:compare <logs>` | Compare suite logs: what regressed, what is flaky |

The commands marked NIM need the optional [NVIDIA NIM backend](docs/nim.md).

---

## Tools

The MCP server exposes four families of tools. Full reference in [docs/](docs/README.md).

| Family | Tools | Reference |
|---|---|---|
| Antigravity (`gemini_*`) | `gemini_prompt`, workflow tools (`gemini_index`, `gemini_review`, `gemini_security_review`, `gemini_find_usages`, `gemini_explain_error`, `gemini_summarize`, `gemini_semantic_search`, `gemini_document`), `gemini_start` for background jobs, status | [docs/agy.md](docs/agy.md) |
| NVIDIA NIM (`nim_*`, optional) | Prompts, reviews, a read-only agent (`nim_agent`) and its roles: `nim_scout`, `nim_first_pass_review`, `nim_triage_log` and `nim_explain_row` | [docs/nim.md](docs/nim.md) |
| Shared (`castor_*`) | Collect background jobs, manage sessions, clear the cache. Works with either backend. | [docs/agy.md](docs/agy.md#shared-tools) |
| Run tier (`castor_*`) | `castor_run_start` starts an allowlisted suite script in the background, `castor_runs` lists past runs, `castor_compare_runs` compares logs | [docs/run-tier.md](docs/run-tier.md) |

---

## Background Test Runs

Got a test suite that takes ten minutes? Castor can run it in the background
while Claude keeps working. When it ends you get the verdict and the rows that
failed, so Claude usually doesn't need to read the whole log.

It runs your project's own scripts, so it stays off until you turn it on in two
places (macOS and Linux):

1. Add `.castor/run.json` to your project with the scripts Castor may start:

   ```json
   {
     "allow": ["scripts/test.sh"],
     "log_format": "pytest"
   }
   ```

   The script has to be executable. Leave out `log_format` if your suite prints
   Castor's default layout, or describe your own.

2. List the project in `CASTOR_RUN_ROOTS` when you register the server. If Castor
   is already registered, run `claude mcp remove claude-castor -s user` first, and
   pass any other variables you had set (like `NVIDIA_API_KEY`) again:

   ```bash
   claude mcp add -s user claude-castor \
     -e CASTOR_RUN_ROOTS=/absolute/path/to/your-project \
     -- /absolute/path/to/uv run --extra dekko --directory /absolute/path/to/claude-castor server.py
   ```

Restart Claude Code and try `/castor:run scripts/test.sh`. Castor never kills a
run. If one goes long, it gives you the process id and you decide. The full list
of settings is in [docs/run-tier.md](docs/run-tier.md).

---

## Documentation

- [docs/agy.md](docs/agy.md): the `gemini_*` tools, agent mode, sessions, caching
- [docs/nim.md](docs/nim.md): the optional NVIDIA NIM backend (setup, tools, configuration)
- [docs/run-tier.md](docs/run-tier.md): background suite runs and run compare
- [docs/troubleshooting.md](docs/troubleshooting.md)
- [docs/development.md](docs/development.md): checks to run before committing, evals, roadmap
- [GEMINI.md](GEMINI.md): the prompting guide Claude reads (installed to `~/.claude/`)
