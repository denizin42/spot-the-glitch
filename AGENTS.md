# AGENTS.md — Universal & OpenAI Codex Agent Guide for `spot-the-glitch` (CS 440 Group 2)

This file configures **OpenAI Codex CLI (`codex`)**, **ChatGPT Coding Agents**, **Cursor**, **GitHub Copilot**, and any universal AI agent working in **`spot-the-glitch`**. This repository is vendor-neutral so every teammate in **CS 440 Group 2** can use their preferred AI coding tool (OpenAI, Claude Code, or Gemini).

## 1. Project Overview & Team
* **Project:** *Spot the Glitch: Evaluating Vision-Language Models as Automated Visual QA Test Oracles for Video Games* (**UISE 2027**).
* **Group 2 Members:**
  * **David Jablonski** (`@denizin42`)
  * **James Richardson** (`@RichardsonJC`)
  * **Chris Mills** (`@chris-mills03`)
* **Primary Notebook:** [`CS440_Group2_Final_Project.ipynb`](CS440_Group2_Final_Project.ipynb)
* **Project Tracking:** **ZenHub** board synced with GitHub Issues `#1`–`#8` and [`conductor/`](conductor/index.md) (`uise2027_benchmark_and_report_20261025`).

---

## 2. 🚨 CS 440 Academic Integrity & Hands-On Scaffolding Policy (MANDATORY)
> **STRICT RULE 1 (NO AI IN REPORT):** Per CSU CS 440 policy, **AI tools (OpenAI Codex, ChatGPT, Claude Code, Gemini, Copilot) may NEVER be used to write the final project report prose or narrative interpretation.**
> * **Strictly Human-Only:** All Markdown report cells in `CS440_Group2_Final_Project.ipynb` marked with `✍️ [HUMAN-AUTHORED REPORT SECTION — NO AI]`.
> * Never remove or overwrite `✍️ [HUMAN-AUTHORED REPORT SECTION — NO AI]` markers with AI-generated analysis prose.
>
> **STRICT RULE 2 (HANDS-ON `TODO` SCAFFOLDING):** Core algorithmic methods in `src/spot_the_glitch/` and experimental cells in `CS440_Group2_Final_Project.ipynb` are intentionally structured as `TODO (Issue #1–#6)` exercises for teammates to implement themselves. Do **not** bulk-solve `TODO` stubs unprompted; verify completed modules with `PYTHONPATH=src pytest tests/<file>.py --strict-todo`.

---

## 3. Build, Lint, & Test Commands
Before committing or opening a Pull Request, every agent and developer must run:
```bash
# Static AST checks, SemVer alignment check, Notebook academic integrity guard, and Ruff linter
make lint

# Unit & Finite State Machine (VisualQAOracleFSM) test suite
make test

# Fault-injection mutation test suite (9 mutants — must maintain 100.0% mutation score)
make mutation-test

# Offline end-to-end smoke test on synthetic fixtures ($0 API cost)
make smoke-test
```

---

## 4. Multi-Provider VLM Architecture
`spot-the-glitch` supports OpenAI, Anthropic Claude, Google Gemini, and offline Mock detectors via `get_detector()` in `src/spot_the_glitch/models/__init__.py`:
* **OpenAI (`OPENAI_API_KEY`):** `OpenAIVLMDetector` (`gpt-4o`, `gpt-4o-mini`) in `src/spot_the_glitch/models/vlm_openai.py`.
* **Anthropic Claude (`ANTHROPIC_API_KEY`):** `ClaudeVLMDetector` (`claude-3-5-sonnet-latest`, `claude-3-7-sonnet`, `claude-3-5-haiku`) in `src/spot_the_glitch/models/vlm_claude.py`.
* **Google Gemini (`GEMINI_API_KEY`):** `GeminiVLMDetector` (`gemini-2.5-flash`, `gemini-1.5-pro`) in `src/spot_the_glitch/models/vlm_gemini.py`.
* **CLIP Baseline (Offline/Local):** `CLIPLinearProbeDetector` in `src/spot_the_glitch/models/clip_baseline.py`.
* **Deterministic Mock (CI/Offline):** `MockVLMDetector` in `src/spot_the_glitch/models/vlm_mock.py`.

---

## 5. Git, SemVer, & ZenHub Workflow
1. **Branching:** Never commit or push directly to `main`. Create a feature branch (`feat/issue-N-description`).
2. **Code Style:** Use clean top-level imports, pass `ruff check src/ tests/ scripts/` with zero warnings, and follow Test-Driven Development (TDD).
3. **SemVer & Changelog:** Keep `pyproject.toml`, `src/spot_the_glitch/__init__.py`, and `CHANGELOG.md` (Keep a Changelog v1.1.0) aligned.
4. **ZenHub Integration:** Link every branch and PR to its GitHub/ZenHub Issue (`#1`–`#8`) using `Connects to #<id>` or `Closes #<id>` in the PR description, and update `conductor/tracks/uise2027_benchmark_and_report_20261025/plan.md`.
