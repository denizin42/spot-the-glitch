# CLAUDE.md — Claude Code Guide for `spot-the-glitch` (CS 440 Group 2)

Welcome to **`spot-the-glitch`**! This repository is **AI-assistant agnostic** and is configured to work out of the box with **Anthropic Claude Code** (`claude`), **OpenAI Codex / ChatGPT** (`codex`), and **Google Gemini** (`gemini`).

## 1. Project Overview & Team
* **Title:** *Spot the Glitch: Evaluating Vision-Language Models as Automated Visual QA Test Oracles for Video Games* (Target Venue: **UISE 2027**).
* **Group 2 Team:**
  * **David Jablonski** (`@denizin42`)
  * **James Richardson** (`@RichardsonJC`)
  * **Chris Mills** (`@chris-mills03`)
* **Primary Notebook:** [`CS440_Group2_Final_Project.ipynb`](CS440_Group2_Final_Project.ipynb)
* **Project Management:** **ZenHub** (synced with GitHub Issues `#1`–`#8`) + [`conductor/`](conductor/index.md) track `uise2027_benchmark_and_report_20261025`.

---

## 2. 🚨 CS 440 Academic Integrity & Hands-On Scaffolding Policy (MANDATORY)
> **STRICT RULE 1 (NO AI IN REPORT):** Per CSU CS 440 policy, **AI tools (Claude Code, OpenAI, Gemini, Copilot) may NEVER be used to write the final project report prose or narrative interpretation.**
> * **Strictly Human-Only:** All Markdown cells in `CS440_Group2_Final_Project.ipynb` (and any report files) marked with `✍️ [HUMAN-AUTHORED REPORT SECTION — NO AI]`.
> * Do **NOT** delete or replace `✍️ [HUMAN-AUTHORED REPORT SECTION — NO AI]` markers with AI-generated report prose. Our pre-commit hook (`scripts/lint_and_check.py`) enforces this automatically.
>
> **STRICT RULE 2 (HANDS-ON `TODO` SCAFFOLDING):** Core algorithmic methods in `src/spot_the_glitch/` and experimental cells in `CS440_Group2_Final_Project.ipynb` are intentionally structured as `TODO (Issue #1–#6)` stubs so David, James, and Chris learn the algorithms by writing them. Do **not** bulk-fill all `TODO` stubs unprompted; act as a tutor/code reviewer and verify teammate implementations using `PYTHONPATH=src pytest tests/<file>.py --strict-todo`.

---

## 3. Essential Commands for Claude Code
Always run verification before committing or opening a PR:
```bash
# 1. Run static AST checks, SemVer check, Notebook integrity guard, and Ruff linter
make lint

# 2. Run all unit & Finite State Machine (FSM) tests
make test

# 3. Run the fault-injection mutation testing suite (must maintain 100% kill rate)
make mutation-test

# 4. Run end-to-end synthetic smoke test (offline, $0 API cost)
make smoke-test
```

### Custom Claude Code Slash Commands (`.claude/commands/`)
When running `claude` in the terminal or IDE, you can invoke:
* `/project:verify` — Runs `make lint`, `make test`, and `make mutation-test`.
* `/project:benchmark` — Runs the CLIP/VLM benchmark pipeline (`gemini`, `openai`, `claude`, or `mock`).
* `/project:zenhub-task` — Picks up a ZenHub/GitHub issue (`#1`–`#8`), creates a feature branch, and prepares a ZenHub-linked PR.

---

## 4. Architecture & Multi-Provider VLM Support
* `src/spot_the_glitch/datasets/` — Loaders for `VideoGameQA-Bench`, `GlitchBench`, `RefGlitch-Bench`, and deterministic synthetic fixtures.
* `src/spot_the_glitch/models/` — Multi-provider detectors:
  * `CLIPLinearProbeDetector` (`clip_baseline.py`) — RQ1 supervised baseline.
  * `ClaudeVLMDetector` (`vlm_claude.py`) — Anthropic Claude (`claude-3-5-sonnet-latest`, `claude-3-7-sonnet`, `claude-3-5-haiku`) using `ANTHROPIC_API_KEY`.
  * `OpenAIVLMDetector` (`vlm_openai.py`) — OpenAI (`gpt-4o`, `gpt-4o-mini`) using `OPENAI_API_KEY`.
  * `GeminiVLMDetector` (`vlm_gemini.py`) — Google Gemini (`gemini-2.5-flash`, `gemini-1.5-pro`) using `GEMINI_API_KEY`.
  * `MockVLMDetector` (`vlm_mock.py`) — Deterministic offline CRC32 mock for CI & zero-cost local runs.
* `src/spot_the_glitch/evaluation/fsm.py` — `VisualQAOracleFSM` two-tier triage state machine (`IDLE` -> `FAST_SCREEN_CLIP` -> `VLM_ESCALATED` -> `GLITCH_FLAGGED` / `ALERT_SUPPRESSED`).
* `src/spot_the_glitch/evaluation/mutation_runner.py` — `MutationTestingHarness` (9 fault-injection mutants).

---

## 5. Git, SemVer, & ZenHub Workflow
1. **Never push directly to `main`.** Always create a feature branch (`feat/issue-N-short-desc` or `fix/issue-N-short-desc`).
2. **Test-Driven Development (TDD):** Write or update tests in `tests/` first, then implement code in `src/spot_the_glitch/`.
3. **Semantic Versioning & Changelog:** Keep `pyproject.toml`, `src/spot_the_glitch/__init__.py`, and `CHANGELOG.md` (Keep a Changelog format) synchronized.
4. **ZenHub Issue Linking:** Reference the GitHub/ZenHub Issue in commits and PR descriptions using `Connects to #<issue-number>` or `Closes #<issue-number>` so the ZenHub board automatically moves cards across pipelines (*Backlog → In Progress → Review/QA → Done*).
