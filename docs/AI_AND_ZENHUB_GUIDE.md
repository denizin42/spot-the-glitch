# Multi-Agent AI (Claude Code, OpenAI, Gemini) & ZenHub Team Guide

This guide explains how **CS 440 Group 2** (*David Jablonski `@denizin42`, James Richardson `@RichardsonJC`, Chris Mills `@chris-mills03`*) can work on **`spot-the-glitch`** using **any AI coding assistant** (**Anthropic Claude Code**, **OpenAI Codex / ChatGPT / Copilot**, or **Google Gemini**) alongside our **ZenHub** project board.

No single AI vendor controls this repository—all instruction files are kept in strict parity and verified by `make lint`.

---

## 1. Repository Configuration by AI Tool

| AI Tool / Ecosystem | Auto-Loaded Config File(s) | Custom Commands / Config |
| :--- | :--- | :--- |
| **Anthropic Claude Code** (`claude` CLI & VS Code) | [`CLAUDE.md`](../CLAUDE.md) | [`.claude/settings.json`](../.claude/settings.json), [`.claude/commands/`](../.claude/commands/) (`/project:verify`, `/project:benchmark`, `/project:zenhub-task`) |
| **OpenAI Codex CLI & Agents** (`codex` / ChatGPT) | [`AGENTS.md`](../AGENTS.md) | [`.codex/config.yaml`](../.codex/config.yaml) |
| **GitHub Copilot / Cursor (OpenAI/Claude IDE)** | [`.github/copilot-instructions.md`](../.github/copilot-instructions.md), [`AGENTS.md`](../AGENTS.md) | Automatic in VS Code / JetBrains / Cursor |
| **Google Gemini CLI / Antigravity** (`gemini`) | [`GEMINI.md`](../GEMINI.md) | [`conductor/`](../conductor/index.md) track `uise2027_benchmark_and_report_20261025` |

---

## 2. Quickstart: If You Have Never Used Claude Code (`claude`)

**Claude Code** is Anthropic's terminal and VS Code coding agent. When you launch `claude` inside `spot-the-glitch`, it automatically reads [`CLAUDE.md`](../CLAUDE.md) and loads our custom slash commands from [`.claude/commands/`](../.claude/commands/).

### Install & Launch
```bash
# 1. Install Claude Code globally via npm
npm install -g @anthropic-ai/claude-code

# 2. Start Claude Code from the repository root
cd spot-the-glitch
claude
```

### Built-in Project Slash Commands in Claude Code
Inside the `claude` prompt, type:
* `/project:verify` — Runs `make lint`, `make test`, and `make mutation-test` automatically.
* `/project:benchmark mock` (or `gpt-4o`, `claude-3-5-sonnet-latest`, `gemini-2.5-flash`) — Runs the CLIP + VLM evaluation scripts.
* `/project:zenhub-task 2` — Inspects GitHub/ZenHub Issue `#2`, creates a feature branch, updates the Conductor track, and prepares a ZenHub-linked Pull Request.

---

## 3. Quickstart: If You Have Never Used OpenAI Codex (`codex`) or OpenAI Tools

**OpenAI Codex CLI** (`@openai/codex`) and OpenAI's coding agents automatically read [`AGENTS.md`](../AGENTS.md) and [`.codex/config.yaml`](../.codex/config.yaml) at the root of the repository.

### Install & Launch OpenAI Codex CLI
```bash
# 1. Install OpenAI Codex CLI globally via npm
npm install -g @openai/codex

# 2. Export your OpenAI API key (or sign in with your ChatGPT Plus/Pro/Team account)
export OPENAI_API_KEY="sk-..."

# 3. Start Codex in the repository root (automatically loads AGENTS.md)
cd spot-the-glitch
codex
```

### Example Prompts in OpenAI Codex / ChatGPT

* *"Follow AGENTS.md to pick up GitHub Issue #3, run TDD tests, and verify with `make lint && make test && make mutation-test`."*
* *"Run the VLM benchmark using `gpt-6-luna` on the `sample` dataset and export the `v1.3.0` evaluation JSON."*

---

## 4. Running VLM Benchmarks with OpenAI, Claude, Gemini, or Offline Mock

Our benchmark codebase (`src/spot_the_glitch/models/`) natively supports all three major VLM providers plus an offline deterministic mock (`$0` API cost):

1. Copy `.env.example` to `.env` and fill in whichever API key(s) your teammate account has:
   ```bash
   cp .env.example .env
   ```
   * `OPENAI_API_KEY=...` (for `gpt-6-luna`, `gpt-5-mini`, `gpt-4.1-mini`, `gpt-4o-mini`, `gpt-4o`)
   * `ANTHROPIC_API_KEY=...` (for `claude-3-5-sonnet-latest`, `claude-3-7-sonnet`, `claude-3-5-haiku`)
   * `GEMINI_API_KEY=...` (for `gemini-3.8-flash`, `gemini-2.5-flash-lite`)
2. Run `scripts/run_vlm_benchmark.py` with any provider:
   ```bash
   # Offline deterministic mock ($0 cost, no API key required)
   PYTHONPATH=src python3 scripts/run_vlm_benchmark.py --dataset sample --model mock-vlm --mock

   # OpenAI gpt-6-luna
   PYTHONPATH=src python3 scripts/run_vlm_benchmark.py --dataset sample --model gpt-6-luna --paradigm zero-shot

   # Anthropic Claude 3.5 Sonnet
   PYTHONPATH=src python3 scripts/run_vlm_benchmark.py --dataset sample --model claude-3-5-sonnet-latest --paradigm few-shot

   # Google Gemini 3.8 Flash
   PYTHONPATH=src python3 scripts/run_vlm_benchmark.py --dataset sample --model gemini-3.8-flash --paradigm reference-based
   ```

---

## 5. ZenHub Project Management Workflow

We use **ZenHub** integrated directly with `denizin42/spot-the-glitch` to manage our sprint board, estimates, and issue pipelines alongside [`conductor/`](../conductor/index.md).

### ZenHub Board Pipelines

| Pipeline | Purpose | Current Issues (`#1`–`#8`, `#29`–`#32`) |
| :--- | :--- | :--- |
| **New Issues / Backlog** | Scoped Track 3 tasks ready for final submission | Issues `#8` (Human-Authored IEEE Report), `#31` (Video), `#32` (`group_2.zip` + Canvas) |
| **In Progress** | Active work on a feature branch (`feat/issue-N-...`) | Synced with `[~]` in `conductor/tracks/.../plan.md` |
| **Review / QA** | Pull Request opened (`Connects to #N`) & passing CI + Mutation Tests | Verified via `make lint && make test && make mutation-test` |
| **Done** | Merged into `main` (`Closes #N`) | Issues `#1`–`#7`, `#29`, `#30` (Closed) |

### How to Link Commits & PRs to ZenHub Automatically
When opening a Pull Request on GitHub (via browser or `gh pr create`), include one of ZenHub's automation keywords in the PR body:
* `Connects to #<issue-number>` — Links the PR to the ZenHub issue card and moves it into **Review / QA**.
* `Closes #<issue-number>` (or `Fixes #<issue-number>`) — Automatically moves the ZenHub card to **Done** when the PR is merged into `main`.
