# 🎮 CS 440 Group 2 — Project Onboarding & Team Guide
**Repository:** [`spot-the-glitch`](https://github.com/denizin42/spot-the-glitch)  
**Project:** *Spot the Glitch: Evaluating Vision-Language Models as Automated Visual QA Test Oracles for Video Games* (Target: ICSE 2027 UISE Workshop)  
**Team:** David Jablonski (`@denizin42`), James Richardson (`@RichardsonJC`), Chris Mills (`@chris-mills03`)  
**Primary Working File:** [`CS440_Group2_Final_Project.ipynb`](CS440_Group2_Final_Project.ipynb)  
**Project Board:** ZenHub synced with GitHub Issues `#1`–`#8`

---

## ⚡ 1-Minute Quick Start (Clone & Auto-Setup)

We have created an automated onboarding script that handles virtual environment creation, editable package installation, Git pre-commit hooks, and agent guide configuration.

### Option A: Standard HTTPS Clone (Recommended for most teammates)
```bash
git clone https://github.com/denizin42/spot-the-glitch.git
cd spot-the-glitch
./scripts/setup.sh
```

### Option B: SSH Clone
```bash
git clone git@github.com:denizin42/spot-the-glitch.git
cd spot-the-glitch
./scripts/setup.sh
```

You can also pass your preferred AI agent directly to `./scripts/setup.sh` (e.g., `./scripts/setup.sh claude` or `./scripts/setup.sh gemini` or `./scripts/setup.sh codex`).

---

## 🤖 Working with Your Preferred AI Coding Agent

This repository is **100% vendor-neutral**. You can use whichever AI tool fits your workflow:

| Agent / Tool | Instructions File | How to Use |
| :--- | :--- | :--- |
| **Claude Code** (`claude`) | [`CLAUDE.md`](CLAUDE.md) | Run `claude` in terminal. Has custom slash commands: `/project:verify`, `/project:benchmark`, `/project:zenhub-task`. |
| **Google Gemini / Antigravity** | [`GEMINI.md`](GEMINI.md) | Read [`GEMINI.md`](GEMINI.md). Runs locally or in Antigravity with full repo context. |
| **OpenAI Codex / ChatGPT** | [`AGENTS.md`](AGENTS.md) | Universal agent config in [`AGENTS.md`](AGENTS.md) + sandbox profiles in `.codex/config.toml`. |
| **Cursor / Copilot** | [`AGENTS.md`](AGENTS.md) | Open in Cursor or VS Code; rules in [`AGENTS.md`](AGENTS.md) govern code style and integrity rules. |

---

## 🚨 Academic Integrity & Scaffolding Policy (MANDATORY)

Please keep these two rules in mind:
1. **Report Writing (Strictly NO AI):** CSU CS 440 policy strictly forbids using AI to write the final project report prose or narrative interpretation. All Markdown cells in `CS440_Group2_Final_Project.ipynb` labeled with `✍️ [HUMAN-AUTHORED REPORT SECTION — NO AI]` must be written 100% by hand. Our pre-commit hook automatically flags AI-style templates in those cells.
2. **Hands-On Code Learning:** The core algorithmic functions in `src/spot_the_glitch/` and the notebook experiment cells are intentionally scaffolded with `TODO (Issue #1–#6)` stubs so our team gets hands-on experience implementing the algorithms ourselves. Use your AI assistant as a pair programmer/reviewer to explain concepts, guide you, and run tests, rather than auto-generating full implementations blindly.

---

## 📂 Repository Structure

```text
spot-the-glitch/
├── CS440_Group2_Final_Project.ipynb   # ⭐ PRIMARY NOTEBOOK: End-to-end pipeline & Human report sections
├── src/spot_the_glitch/              # Modular package source code
│   ├── datasets/                     # Issue #1: Dataset loaders & stratification (base, videogameqa, refglitch)
│   ├── models/                       # Issue #2 & #4: CLIP baseline & Multi-provider VLMs (OpenAI, Claude, Gemini)
│   ├── evaluation/                   # Issue #3 & #6: Precision/Recall/F1/Cost, Mutation testing & FSM Test Oracle
│   ├── analysis/                     # Issue #5: RQ3 Failure Taxonomy & Error categorization
│   └── visualization/                # Plotting utilities for LaTeX/report-ready figures
├── tests/                            # Comprehensive Pytest suite (unit tests, FSM tests, mutation tests)
├── scripts/                          # Automation scripts
│   ├── setup.sh                      # 🚀 One-command onboarding script
│   ├── download_datasets.sh          # Dataset download & verification script
│   ├── run_clip_baseline.py          # RQ1 CLIP baseline runner
│   ├── run_vlm_benchmark.py          # RQ2 VLM benchmark runner
│   ├── run_failure_analysis.py       # RQ3 Failure taxonomy runner
│   └── run_mutation_tests.py         # Fault injection test runner (9 mutants)
├── conductor/                        # Track management & ZenHub task planning
├── AGENTS.md / CLAUDE.md / GEMINI.md # Agent guides for Codex, Claude, and Gemini
├── Makefile                          # Development task runner (lint, test, mutation-test, etc.)
└── pyproject.toml                    # Package metadata & build configuration
```

---

## 📋 Task Breakdown & ZenHub Issues

| Issue | Title | Target Module | Owner / Focus |
| :--- | :--- | :--- | :--- |
| **#1** | Dataset Loaders & Split Curation | `src/spot_the_glitch/datasets/` & Step 2 | VideoGameQA + RefGlitch ingestion & stratified splitting |
| **#2** | RQ1 CLIP Linear Probe Baseline | `src/spot_the_glitch/models/clip_baseline.py` & Step 3 | ViT-B/32 feature extraction & linear probe detector |
| **#3** | RQ2 Evaluation Metrics & Cost Tracker | `src/spot_the_glitch/evaluation/metrics.py`, `cost_tracker.py` & Step 4A | Precision, Recall, F1, latency, and token pricing |
| **#4** | RQ2 Multi-Provider VLM Benchmark | `src/spot_the_glitch/models/` & Step 4B | Structured prompting & multi-VLM execution (Gemini, Claude, GPT-4o) |
| **#5** | RQ3 Failure Taxonomy Analysis | `src/spot_the_glitch/analysis/error_analyzer.py` & Step 6 | Error classification: HUD distraction, subtle physics, texture clipping |
| **#6** | Visual QA FSM Oracle & Mutation Testing | `src/spot_the_glitch/evaluation/fsm.py` & Step 7 | Deterministic state machine oracle & killing 9/9 mutants |
| **#7** | Reproducibility & Artifact Release | `Makefile`, `scripts/`, LaTeX exports | Final benchmarking table export & SemVer release |
| **#8** | Human Report Authoring (NO AI) | `CS440_Group2_Final_Project.ipynb` | Writing the 100% human-authored final report prose |

---

## 🛠️ Daily Workflow Cheatsheet

```bash
# 1. Create/checkout your feature branch for an issue:
git checkout -b feat/issue-<number>-<description>

# 2. Check code style, AST safety, and academic integrity markers:
make lint

# 3. Run unit tests on your module (e.g., datasets):
PYTHONPATH=src pytest tests/test_datasets.py -v

# 4. Run the full verification suite before pushing:
make lint && make test && make mutation-test

# 5. Push and open your PR:
git push -u origin feat/issue-<number>-<description>
```
