# 🎮 CS 440 Group 2 — Project Onboarding & Team Guide

**Repository:** [`denizin42/spot-the-glitch`](https://github.com/denizin42/spot-the-glitch)  
**Project:** *Spot the Glitch: Evaluating Vision-Language Models as Automated Visual QA Test Oracles for Video Games* (Target: ICSE 2027 UISE Workshop)  
**Release:** `v1.3.0` (`132` passing tests, `92%` coverage, `9/9` mutants killed)  
**Team:** David Jablonski (`@denizin42`), James Richardson (`@RichardsonJC`), Chris Mills (`@chris-mills03`)  
**Primary Working File:** [`CS440_Group2_Final_Project.ipynb`](CS440_Group2_Final_Project.ipynb)  
**Results & Metrics Reference:** [`docs/RESULTS_AND_INTERPRETATION.md`](docs/RESULTS_AND_INTERPRETATION.md)  
**Project Board:** ZenHub synced with GitHub Issues (`#1`–`#7`, `#29`–`#30` **Done**; Track 3 `#8`, `#31`, `#32` **Open**)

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

You can also pass your preferred AI agent directly to `./scripts/setup.sh` (e.g., `./scripts/setup.sh claude`, `./scripts/setup.sh gemini`, or `./scripts/setup.sh codex`).

---

## 📊 Inspect Existing Results Right Away (No API Key Needed)

All `v1.3.0` (plus historical `v1.2.0` and `v1.1.0`) benchmark outputs, figures, LaTeX tables, and MLflow GenAI traces (`gemini-3.8-flash`, `gpt-6-luna`, `gemini-2.5-flash-lite`, `CLIP ViT-B/32`, `SigLIP-base-p16`, `CLIP+SigLIP 1280d`, and Two-Tier FSM combinations) are already generated and saved in the repository:

1. **Read the factual results & metric guide:** [`docs/RESULTS_AND_INTERPRETATION.md`](docs/RESULTS_AND_INTERPRETATION.md) (metric formulas, verified multi-model tables, tuning ablation log, and figure-to-RQ map).
2. **Browse all 38 MLflow runs + 13 GenAI traces (Gemini & OpenAI) locally:**

```bash
make mlflow-ui
# Runs & metrics:   http://127.0.0.1:5000/#/experiments/1/runs
# GenAI trace view: http://127.0.0.1:5000/#/experiments/1/overview?workflowType=genai
```

3. **Open publication figures, LaTeX tables & paper template:**
   - Figures: `reports/figures/v1.3.0_*.png` (8 figures covering dataset gallery, RQ1, RQ2, Pareto, RQ3, 3-step tuning progression, All-vs-All matrix, and Two-Tier FSM triage)
   - LaTeX table: [`reports/tables/v1.3.0_uise_benchmark_table.tex`](reports/tables/v1.3.0_uise_benchmark_table.tex) (preserving `v1.2.0` and `v1.1.0` tables alongside)
   - Prose-free IEEEtran scaffold: [`reports/paper/main.tex`](reports/paper/main.tex) (for 100% human-authored Issue #8 report)
4. **Run the notebook with cached results (`$0.00`) or live APIs:**
   - **Use cached team results (no API keys needed):** Open [`CS440_Group2_Final_Project.ipynb`](CS440_Group2_Final_Project.ipynb) and leave `.env` keys unset (or set `USE_LIVE_GEMINI = False`, `USE_LIVE_OPENAI = False`, `USE_LIVE_CLAUDE = False` in Step 4B Cell 10). Any provider with saved `outputs/eval_v1.3.0_*.json` or `outputs/.ckpt_v1.3.0_*.jsonl` files automatically replays via `SavedEvalReplayDetector` at `$0.00`.
   - **Run live API calls:** Copy `.env.example` to `.env`, uncomment your key (`GEMINI_API_KEY`, `OPENAI_API_KEY`, or `ANTHROPIC_API_KEY`), and set the matching `USE_LIVE_* = True` in Cell 10. Existing `.ckpt_v1.3.0_*.jsonl` files are automatically resumed so already-evaluated frames are not re-billed.

---

## 🤖 Working with Your Preferred AI Coding Agent

This repository is **100% vendor-neutral**. You can use whichever AI tool fits your workflow (see [`docs/AI_AND_ZENHUB_GUIDE.md`](docs/AI_AND_ZENHUB_GUIDE.md) for full setup):

| Agent / Tool | Instructions File | How to Use |
| :--- | :--- | :--- |
| **Claude Code** (`claude`) | [`CLAUDE.md`](CLAUDE.md) | Run `claude` in terminal. Custom slash commands: `/project:verify`, `/project:benchmark`, `/project:zenhub-task`. |
| **Google Gemini / Antigravity** | [`GEMINI.md`](GEMINI.md) | Read [`GEMINI.md`](GEMINI.md). Runs locally or in Antigravity with full repo context. |
| **OpenAI Codex / ChatGPT** | [`AGENTS.md`](AGENTS.md) | Universal agent config in [`AGENTS.md`](AGENTS.md) + sandbox profiles in `.codex/config.toml`. |
| **Cursor / Copilot** | [`AGENTS.md`](AGENTS.md) | Open in Cursor or VS Code; rules in [`AGENTS.md`](AGENTS.md) govern code style and integrity rules. |

---

## 🚨 Academic Integrity Policy (MANDATORY)

1. **Report Writing (Strictly NO AI):** CSU CS 440 policy strictly forbids using AI to write the final project report prose or narrative interpretation. All Markdown cells in `CS440_Group2_Final_Project.ipynb` labeled with `✍️ [HUMAN-AUTHORED REPORT SECTION — NO AI]` and the 4+ page IEEE two-column PDF report (**Issue #8**) must be written **100% by hand**. Our pre-commit hook (`scripts/lint_and_check.py`) automatically checks that placeholder markers remain intact until human authoring.
2. **Permitted AI Use:** Writing/refactoring Python code, tests, visualization scripts, MLflow instrumentation, and technical engineering documentation (`docs/`).

---

## 📂 Repository Structure

```text
spot-the-glitch/
├── CS440_Group2_Final_Project.ipynb   # ⭐ PRIMARY NOTEBOOK: End-to-end pipeline & human report sections
├── docs/                              # Technical docs & Mermaid 12.0.0 architecture diagrams
│   ├── README.md                      # Documentation hub
│   ├── ARCHITECTURE.md                # Package dependency graph & class hierarchies
│   ├── DATASETS.md                    # VideoGameQA-Bench, GlitchBench, RefGlitch & filtering
│   ├── MODELS_AND_EVALUATION.md       # CLIP probe, VLMs, CostTracker, checkpointing & MLflow
│   ├── RESULTS_AND_INTERPRETATION.md  # Teammate results reference, metric glossary & RQ figure map
│   ├── ORACLE_FSM_AND_QA.md           # VisualQAOracleFSM, mutation testing & CI gates
│   └── AI_AND_ZENHUB_GUIDE.md         # Claude Code, Codex/Copilot, Gemini & ZenHub workflow
├── src/spot_the_glitch/               # Modular package source code (92% test coverage)
│   ├── datasets/                      # Dataset loaders, static-image filter & stratified samplers
│   ├── models/                        # CLIP linear probe (3-layer cache) & Gemini/OpenAI/Claude/Mock VLMs
│   ├── evaluation/                    # Metrics, CostTracker, BenchmarkEvaluator, FSM Oracle, Mutation, MLflow
│   ├── analysis/                      # RQ3 Failure Taxonomy, ErrorAnalyzer & matplotlib visualizer
│   └── utils/                         # Image loading, resizing/JPEG helpers & config utilities
├── reports/
│   ├── figures/                       # Versioned publication PNGs (v1.0.0–v1.3.0_*.png)
│   ├── paper/                         # Prose-free IEEEtran LaTeX template (main.tex) for Issue #8
│   └── tables/                        # Escaped IEEEtran LaTeX tables (v1.0.0–v1.3.0_uise_benchmark_table.tex)
├── outputs/                           # Saved evaluation JSON artifacts (eval_v1.0.0–v1.3.0_*.json)
├── mlruns/mlflow.db                   # Local SQLite MLflow tracking DB (38 runs + 13 GenAI traces)
├── tests/                             # 132 Pytest tests (unit, FSM, mutation, MLflow, replay, packaging, lint)
├── scripts/                           # CLI runners (setup, filter, baseline, vlm, analysis, mlflow-sync/trace)
├── conductor/                         # Track specs & plans (Tracks 1 & 2 complete; Track 3 active)
├── Makefile                           # Task runner (lint, test, smoke-test, mutation-test, mlflow-ui, mlflow-sync)
└── pyproject.toml                     # Package metadata & SemVer (1.3.0)
```

---

## 📋 Project Status & GitHub Issues

All engineering tracks (Track 1 & Track 2) are **complete and merged on `main`**. Only **Track 3** deliverables remain open ahead of the Canvas deadline (**Saturday, Nov 28, 2026 at 1:59 AM MST**):

| Issue | Status | Title | Target Deliverable |
| :--- | :---: | :--- | :--- |
| **#1–#7** | Done | Core datasets, CLIP probe, metrics, VLMs, RQ3 taxonomy, FSM Oracle, `v1.0.0` release | Merged on `main` (`123` tests, `9/9` mutants killed) |
| **#29** | Done | Live multi-provider VLM evaluation (`v1.1.0`–`v1.3.0`) + GlitchBench RQ3 | `outputs/eval_v1.3.0_*.json`, `reports/figures/v1.3.0_*.png` |
| **#30** | Done | Publication-ready figures, LaTeX tables, MLflow tracking & GenAI tracing | `reports/tables/v1.3.0_uise_benchmark_table.tex`, `mlruns/mlflow.db` |
| **#8** | **Open** | **Human-Authored Final Report (NO AI)** | 4+ page IEEE two-column (`IEEEtran`) PDF + 3 human notebook blocks |
| **#31** | **Open** | **Walkthrough Video (<= 3 min)** | Demo of repo, notebook/MLflow UI, results & FSM Oracle |
| **#32** | **Open** | **Final Packaging & Canvas Submission** | Clean `group_2.zip` + Canvas upload + CSU Teams peer evaluations |

---

## 🛠️ Daily Workflow Cheatsheet

```bash
# 1. Create/checkout your feature branch (main is protected):
git checkout -b feat/issue-<number>-<description>

# 2. Check code style, SemVer, secret hygiene, and academic integrity markers:
make lint

# 3. Run unit tests on a specific module:
PYTHONPATH=src pytest tests/test_datasets.py -v

# 4. Run the full verification suite before pushing:
make lint && make test && make mutation-test

# 5. Browse saved experiments and GenAI traces locally:
make mlflow-ui

# 6. Push and open your PR:
git push -u origin feat/issue-<number>-<description>
```
