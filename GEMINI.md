# GEMINI.md — Gemini Guide for `spot-the-glitch` (CS 440 Group 2)

This file configures **Google Gemini CLI / Antigravity** for **`spot-the-glitch`** alongside [`CLAUDE.md`](CLAUDE.md) (for Anthropic Claude Code) and [`AGENTS.md`](AGENTS.md) (for OpenAI Codex / ChatGPT / Copilot). All three AI ecosystems follow identical rules and have equal parity in this repository.

## 1. Project & Team Context
* **Title:** *Spot the Glitch: Evaluating Vision-Language Models as Automated Visual QA Test Oracles for Video Games* (**UISE 2027**).
* **Group 2 Team:** David Jablonski (`@denizin42`), James Richardson (`@RichardsonJC`), Chris Mills (`@chris-mills03`).
* **Primary Notebook:** [`CS440_Group2_Final_Project.ipynb`](CS440_Group2_Final_Project.ipynb)
* **Project Management:** **ZenHub** (synced with GitHub Issues `#1`–`#8`) + [`conductor/`](conductor/index.md) track `uise2027_benchmark_and_report_20261025`.

## 2. 🚨 CS 440 Academic Integrity & Hands-On Scaffolding Policy (MANDATORY)
> **STRICT RULE 1 (NO AI IN REPORT):** Per CSU CS 440 policy, **AI tools (Gemini, Claude Code, OpenAI Codex, Copilot) may NEVER be used to write the final project report prose or narrative interpretation.**
> * **Strictly Human-Only:** All Markdown cells in `CS440_Group2_Final_Project.ipynb` marked with `✍️ [HUMAN-AUTHORED REPORT SECTION — NO AI]`.
>
> **STRICT RULE 2 (HANDS-ON `TODO` SCAFFOLDING):** Core algorithmic methods in `src/spot_the_glitch/` and experimental cells in `CS440_Group2_Final_Project.ipynb` are intentionally structured as `TODO (Issue #1–#6)` stubs for David, James, and Chris to implement. Respect the scaffolding boundaries and verify completed modules with `PYTHONPATH=src pytest tests/<file>.py --strict-todo`.

## 3. Verification & Workflow
Always run before committing and pushing:
```bash
make lint && make test && make mutation-test
```
* **Never push directly to `main`.**
* **ZenHub Integration:** Reference GitHub/ZenHub Issues (`#1`–`#8`) using `Connects to #<id>` or `Closes #<id>` in PR descriptions and sync task state in [`conductor/tracks/uise2027_benchmark_and_report_20261025/plan.md`](conductor/tracks/uise2027_benchmark_and_report_20261025/plan.md).
