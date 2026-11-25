# 🎮 "Spot the Glitch": Can Vision-Language Models Replace Manual Visual QA in Games?

[![CI](https://github.com/denizin42/spot-the-glitch/actions/workflows/ci.yml/badge.svg)](https://github.com/denizin42/spot-the-glitch/actions)
[![Version: v0.2.0](https://img.shields.io/badge/version-v0.2.0-green.svg)](CHANGELOG.md)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/downloads/)
[![Target: UISE 2027](https://img.shields.io/badge/Conference_Target-UISE_2027-purple.svg)](#target-and-research-questions-uise-2027)

> **CS440 Term Project — Group 2**  
> **Target Conference:** UISE 2027 (ICSE Workshop on User Interface & Automated Software Engineering)  
> **Authors:** David Jablonski ([@denizin42](https://github.com/denizin42)), James Richardson ([@RichardsonJC](https://github.com/RichardsonJC)), Chris Mills ([@chris-mills03](https://github.com/chris-mills03))  
> **Release History:** See [CHANGELOG.md](CHANGELOG.md) (follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/) & [SemVer](https://semver.org/))

---

## 📌 Executive Summary

Manual visual Quality Assurance (QA) is one of the most expensive and time-consuming bottlenecks in modern game development. While automated unit testing effectively verifies game logic and state machines, detecting visual anomalies—such as **mesh clipping**, **broken T-poses**, **missing magenta textures**, and **corrupted HUD elements**—has traditionally required human playtesters.

This project delivers an empirical benchmark evaluating whether modern **multimodal Vision-Language Models (VLMs)** can serve as reliable automated test oracles, comparing them against a fast, lightweight **CLIP linear-probe baseline** trained on small data splits.

### Core Objectives
1. **Model Comparison:** Benchmark zero-shot, few-shot, and reference-based VLM prompting (e.g., Gemini 2.5 Flash, GPT-4o, open Qwen2-VL) against a cheap CLIP feature linear-probe baseline trained on small splits (`5%`, `10%`, `20%`), reporting **Accuracy**, **False Positive Rate (FPR)**, and **Inference Cost ($) per image**.
2. **Failure Analysis:** Dissect missed glitches across a 4-part visual anomaly taxonomy (**Clipping**, **Animation/Pose**, **Texture**, **UI**) to pinpoint where VLMs fail as automated test oracles and assess developer alert fatigue.
3. **Formal QA Test Oracle & Mutation Verification:** Model the two-tier verification workflow as a deterministic **Finite State Machine (`VisualQAOracleFSM`)** with alert-fatigue confidence gating, backed by a **Fault-Injection Mutation Testing Suite** achieving a **100% mutation score**.

---

## 🎯 Target and Research Questions (UISE 2027)

* **RQ1 (Detection Competence):** How do state-of-the-art zero-shot and few-shot VLMs compare to a lightweight CLIP linear-probe baseline trained on limited data splits (`5%`, `10%`, `20%`)?
* **RQ2 (Economic & Practical Viability):** What is the cost-performance Pareto frontier between expensive cloud VLMs and local linear probes? Can VLMs maintain an acceptably low False Positive Rate ($\text{FPR} < 5\%$) to prevent developer alert fatigue?
* **RQ3 (Failure Taxonomy):** Across which failure categories (**clipping**, **animation/pose**, **texture**, **UI**) do VLMs struggle, and does reference-frame prompting (RefGlitch style) resolve these failure modes?

---

## 📂 Benchmark Datasets

We benchmark directly on established, peer-reviewed game-QA datasets:

| Dataset | Source & Focus | Labels / Access |
| :--- | :--- | :--- |
| **VideoGameQA-Bench** | NeurIPS 2025 (Taesiri et al.) — Visual unit testing, regression pairs, character & UI glitches. | Hugging Face / GitHub |
| **GlitchBench** | CVPR 2024 (Taesiri et al.) — Visual common-sense reasoning (unrealistic physics, floating props, broken rendering). | Image pool (test labels withheld; local team evaluation split supported) |
| **RefGlitch-Bench** | 2026 (Barman et al.) — Reference-based sequential prompting comparing clean gameplay frames vs. glitched frames. | Paired clean/glitch frames |

*Local synthetic fixtures (`data/sample_data/`) are pre-generated so all tests, baselines, notebooks, and CLI tools run immediately out of the box without requiring multi-gigabyte downloads.*

### Filtering to static images

```bash
RAW_DIR=/path/outside/onedrive bash scripts/download_datasets.sh             # skips videos
python3 scripts/filter_datasets.py --raw-dir /path/outside/onedrive          # dry run
python3 scripts/filter_datasets.py --raw-dir /path/outside/onedrive --apply  # write
```

Output goes to `data/processed/filtered_images/<dataset>/` (gitignored). Load it with, for example,
`get_dataset("videogameqa", root_dir="data/processed/filtered_images/videogameqa")`.
Filtered GlitchBench has no labels, and its loader currently defaults every unlabelled image to
glitched, so do not report accuracy on it without adding annotations.

---

## 🏗️ Repository Architecture

```text
spot-the-glitch/
├── .github/
│   ├── workflows/ci.yml             # Automated CI: linter, unit/FSM/mutation tests, dry-run CLI
│   ├── ISSUE_TEMPLATE/              # Structured bug reports & benchmark experiment logs
│   └── PULL_REQUEST_TEMPLATE.md     # Group 2 peer review checklist
├── .githooks/
│   └── pre-commit                   # Git pre-commit hook (linter, static checker, pytest)
├── .pre-commit-config.yaml          # Pre-commit framework configuration (ruff, static checks, pytest)
├── conductor/                       # Conductor project management, workflow, & track plans
│   ├── index.md                     # Conductor hub & GitHub Issues roadmap (#1–#8)
│   ├── CONDUCTOR_SUMMARY.md         # Executive summary of active track & milestones
│   ├── tracks.md                    # Master Conductor Track Registry
│   └── tracks/uise2027_benchmark_and_report_20261025/
├── configs/
│   ├── default.yaml                 # Global parameters, SemVer (0.2.0), & seed configuration
│   ├── taxonomy.yaml                # 4-category taxonomy rules & keywords
│   └── models/                      # Model & prompt configs (CLIP, Gemini, OpenAI)
├── data/
│   ├── sample_data/                 # Built-in synthetic test fixtures (clipping, T-pose, etc.)
│   └── raw/                         # Raw benchmark dataset storage (gitignored)
├── CS440_Group2_Final_Project.ipynb # Primary end-to-end Jupyter Notebook for Group 2
├── notebooks/
│   └── 01_quickstart_group2.ipynb   # Synchronized notebook mirror inside notebooks/
├── outputs/                         # SemVer-tagged evaluation JSONs (eval_v0.2.0_*.json)
├── reports/
│   ├── figures/                     # SemVer-tagged figures (v0.2.0_*.png)
│   └── tables/                      # SemVer-tagged UISE 2027 LaTeX tables (v0.2.0_*.tex)
├── scripts/
│   ├── filter_datasets.py           # Static-image dataset filter & storage report
│   ├── download_datasets.sh         # Dataset acquisition instructions & automation
│   ├── lint_and_check.py            # Pre-commit static code checker, SemVer & AI-report guard
│   ├── run_clip_baseline.py         # CLIP feature extraction & linear probe CLI
│   ├── run_vlm_benchmark.py         # Multi-model VLM benchmark harness
│   ├── run_failure_analysis.py      # Taxonomy failure breakdown & LaTeX table generator
│   ├── run_mutation_tests.py        # Fault-injection mutation testing CLI runner
│   └── sync_github_issues.sh        # Syncs GitHub Issues #1-#8 with hands-on TODO roadmap
├── src/spot_the_glitch/             # Core Python package (v0.2.0 — hands-on TODO stubs)
│   ├── analysis/                    # Taxonomy definitions, ErrorAnalyzer, plots & SemVer exporters
│   ├── datasets/                    # VideoGameQA, GlitchBench, RefGlitch, Sample loaders
│   ├── evaluation/                  # Metrics, CostTracker, VisualQAOracleFSM, MutationTestingHarness
│   ├── models/                      # CLIP Linear Probe, Gemini, OpenAI, Claude, Mock VLM
│   └── utils/                       # Image utilities & static code/hygiene checker
├── tests/                           # Autograder unit, FSM, linter, & mutation test suite (37 tests)
│   └── conftest.py                  # Marks unimplemented TODO stubs as XFAIL (or --strict-todo)
├── CHANGELOG.md                     # Keep a Changelog & SemVer release notes
├── CONTRIBUTING.md                  # Group 2 branching rules, roles & PR checklist
├── Makefile                         # Developer commands (make test, make lint, make mutation-test)
└── pyproject.toml                   # PEP 518/621 package specification
```

---

## 📓 Primary Jupyter Notebook Workflow (`CS440_Group2_Final_Project.ipynb`)

The entire project workflow—dataset gallery visualization, CLIP linear-probe scaling (`5%`, `10%`, `20%`, `50%`), zero-shot/few-shot/reference-based VLM evaluation, Cost vs. Accuracy Pareto plots, the 4-category Failure Taxonomy breakdown, FSM Oracle trace inspection, and Mutation Testing verification—is self-contained inside **[`CS440_Group2_Final_Project.ipynb`](CS440_Group2_Final_Project.ipynb)**.

### 🛠️ Hands-On Team Implementation Roadmap (`TODO (Issue #1–#6)`)

To ensure **David, James, and Chris** understand every algorithm, metric formula, and failure mode deeply enough to write the final report from scratch, the repository's data schemas, VLM SDK plumbing, and automated test suite are scaffolded while the **5 core algorithmic modules** and **notebook experiment cells** are structured as hands-on `TODO` exercises:

| Issue | Notebook Step | Core Python Files to Implement (`TODO`) | Verification Command (Autograder) |
| :--- | :--- | :--- | :--- |
| **[#1](https://github.com/denizin42/spot-the-glitch/issues/1)** | **Step 2** | `datasets/base.py` (`filter_by_glitch_type`, `get_distribution`, `stratified_split`), `videogameqa.py`, `refglitch.py` | `PYTHONPATH=src pytest tests/test_datasets.py --strict-todo` |
| **[#2](https://github.com/denizin42/spot-the-glitch/issues/2)** | **Step 3 (RQ1)** | `models/clip_baseline.py` (`extract_features`, `fit`, `predict`) | `PYTHONPATH=src pytest tests/test_clip_baseline.py --strict-todo` |
| **[#3](https://github.com/denizin42/spot-the-glitch/issues/3)** | **Step 4 & 5 (RQ2)** | `evaluation/metrics.py` (`compute_counts`, `calculate_metrics`), `cost_tracker.py`, `models/prompts.py` | `PYTHONPATH=src pytest tests/test_metrics.py tests/test_prompts.py tests/test_vlm_providers.py --strict-todo` |
| **[#4](https://github.com/denizin42/spot-the-glitch/issues/4)** | **Step 4B (RQ2/RQ3)** | `models/prompts.py` (`REFERENCE_BASED_SYSTEM_PROMPT` & paired clean-vs-glitch evaluation) | `PYTHONPATH=src pytest tests/test_prompts.py --strict-todo` |
| **[#5](https://github.com/denizin42/spot-the-glitch/issues/5)** | **Step 6 (RQ3)** | `analysis/error_analyzer.py` (`ErrorAnalyzer.analyze`) | `PYTHONPATH=src pytest tests/test_evaluator.py --strict-todo` |
| **[#6](https://github.com/denizin42/spot-the-glitch/issues/6)** | **Step 7 (Oracle)** | `evaluation/fsm.py` (`VisualQAOracleFSM.trigger`, `process_sample`) | `PYTHONPATH=src pytest tests/test_fsm.py tests/test_mutation.py --strict-todo && make mutation-test` |
| **[#7](https://github.com/denizin42/spot-the-glitch/issues/7)** | **All Steps (`v1.0.0`)** | Bump SemVer to `1.0.0`, execute completed notebook end-to-end, export `v1.0.0_*` figures & LaTeX table | `make lint && PYTHONPATH=src pytest tests/ --strict-todo` |
| **[#8](https://github.com/denizin42/spot-the-glitch/issues/8)** | **Report Sections** | **✍️ 100% Human-Authored Report (NO AI)** in `CS440_Group2_Final_Project.ipynb` | Verified by `check_notebook_academic_integrity` |

* **How `tests/conftest.py` Works While Teammates Code in Parallel:** Running `make test` automatically marks unimplemented `NotImplementedError("TODO ...")` stubs as `XFAIL` so teammates can commit and push incremental progress on their assigned issue without CI failing on another teammate's unfinished module. Passing `--strict-todo` treats any remaining `TODO` stub in the target test file as a hard failure.

> **⚠️ CS 440 Academic Integrity & AI Usage Policy:**
> - **Code, Data Pipelines, & Plotting (Hands-On + AI Code Review Permitted):** Teammates write the core `TODO` implementations and use AI tools as Socratic tutors or isolated code reviewers (`code-reviewer`).
> - **Written Report & Analysis (100% Human-Authored — NO AI):** Per CS 440 course policy, **AI may NOT be used to write the project report**. Inside `CS440_Group2_Final_Project.ipynb`, all narrative interpretation blocks are marked with `✍️ [HUMAN-AUTHORED REPORT SECTION — NO AI]` as empty placeholders for David, James, and Chris to write in their own words. An automated static guard (`check_notebook_academic_integrity`) verifies these human-only sections on every commit.

---

## 🏷️ Semantic Versioning on Generated Artifacts (`v0.2.0`)

All evaluation JSON files, figures, and LaTeX tables generated by the pipeline or Jupyter Notebook are automatically prefixed with the active semantic version (`spot_the_glitch.__version__ == "0.2.0"` -> `v0.2.0`) so experimental runs remain traceable across releases:

- **Evaluation JSON Reports (`outputs/`):**
  - `outputs/eval_v0.2.0_mock-vlm_zero-shot.json` (contains `"artifact_version": "v0.2.0"`)
  - `outputs/eval_v0.2.0_mock-vlm_few-shot.json`
  - `outputs/eval_v0.2.0_mock-vlm_reference-based.json`
- **Publication Figures (`reports/figures/`):**
  - `reports/figures/v0.2.0_dataset_gallery.png`
  - `reports/figures/v0.2.0_rq1_clip_probe_scaling.png`
  - `reports/figures/v0.2.0_rq2_model_comparison.png`
  - `reports/figures/v0.2.0_rq2_cost_accuracy_pareto.png`
  - `reports/figures/v0.2.0_rq3_taxonomy_recall.png`
- **UISE 2027 LaTeX Tables (`reports/tables/`):**
  - `reports/tables/v0.2.0_uise_benchmark_table.tex`

---

## 🔄 Automated Visual QA Test Oracle Finite State Machine (FSM)

To formalize how an automated game QA pipeline balances inference cost and suppresses false alarms ($\text{FPR} < 5\%$), [`src/spot_the_glitch/evaluation/fsm.py`](src/spot_the_glitch/evaluation/fsm.py) implements `VisualQAOracleFSM`:

```mermaid
stateDiagram-v2
    [*] --> IDLE
    IDLE --> INGESTING_FRAME: LOAD_FRAME
    INGESTING_FRAME --> RUNNING_CLIP_PROBE: FRAME_VALID
    INGESTING_FRAME --> QUARANTINED_ERROR: FRAME_CORRUPT
    RUNNING_CLIP_PROBE --> VERIFIED_CLEAN: CLIP_CONFIDENT_CLEAN
    RUNNING_CLIP_PROBE --> ESCALATING_TO_VLM: CLIP_AMBIGUOUS_OR_ANOMALY
    ESCALATING_TO_VLM --> VERIFIED_CLEAN: VLM_CONFIRMED_CLEAN
    ESCALATING_TO_VLM --> CLASSIFYING_TAXONOMY: VLM_DETECTED_ANOMALY
    ESCALATING_TO_VLM --> QUARANTINED_ERROR: VLM_ERROR
    CLASSIFYING_TAXONOMY --> FLAGGED_GLITCH: TAXONOMY_CONFIRMED
    CLASSIFYING_TAXONOMY --> SUPPRESSED_ALERT: ALERT_FATIGUE_SUPPRESSED
    VERIFIED_CLEAN --> IDLE: RESET
    FLAGGED_GLITCH --> IDLE: RESET
    SUPPRESSED_ALERT --> IDLE: RESET
    QUARANTINED_ERROR --> IDLE: RESET
```

Run the FSM test suite directly with:
```bash
make fsm-test
```

---

## 🧬 Mutation Testing & Pre-Commit Linter Hooks

### Fault-Injection Mutation Testing (`make mutation-test`)
[`src/spot_the_glitch/evaluation/mutation_runner.py`](src/spot_the_glitch/evaluation/mutation_runner.py) injects **9 targeted software mutants** into our metric formulas (FPR denominator swap, FNR inversion, Precision/Recall swap, Accuracy TN omission, F1 arithmetic mean), FSM transition guards (bypassing alert-fatigue suppression, swallowing illegal transitions), taxonomy alias resolution, and VLM token cost accounting. Our test oracle kills **9/9 (100.0%)** of injected mutants:

```bash
make mutation-test
```

### Pre-Commit Linter & Static Code Checker (`make hooks` / `make lint`)
We enforce code quality before every commit using `.githooks/pre-commit`, `.pre-commit-config.yaml`, and [`scripts/lint_and_check.py`](scripts/lint_and_check.py):
1. **SemVer Alignment Check:** Verifies `pyproject.toml`, `configs/default.yaml`, and `spot_the_glitch.__version__` match (`0.2.0`).
2. **AST Syntax & Secret Hygiene Check:** Parses all Python files in `src/`, `tests/`, and `scripts/` and scans against accidental API key leaks.
3. **Academic Integrity Guard:** Verifies `CS440_Group2_Final_Project.ipynb` retains all `✍️ [HUMAN-AUTHORED REPORT SECTION — NO AI]` placeholders.
4. **Ruff Linter & Pytest Suite:** Runs `ruff check` and the full 29-test `pytest` suite (including FSM and mutation tests).

```bash
# Enable the Git pre-commit hook locally:
make hooks

# Run linter and static checks manually:
make lint
```

---

## ⚡ Quick Start

### 1. Clone & Setup Environment

```bash
cd final_project/spot-the-glitch
pip install -e ".[dev]"
make hooks
```

### 2. Run Full Test Suite (Unit + FSM + Mutation + Linter)

```bash
make lint
make test
make mutation-test
```

### 3. Run CLIP Linear-Probe Baseline (Small Split: 20%)

```bash
python3 scripts/run_clip_baseline.py --split 0.20
# or: make baseline
```

### 4. Run VLM Benchmark (Offline Mock or Live API)

```bash
# Offline simulation (no API keys required):
python3 scripts/run_vlm_benchmark.py --mock --model mock-vlm --paradigm zero-shot

# Live Gemini VLM (requires GEMINI_API_KEY in .env):
python3 scripts/run_vlm_benchmark.py --model gemini-2.5-flash --paradigm zero-shot
```

### 5. Generate Failure Taxonomy Report & SemVer Paper Table

```bash
python3 scripts/run_failure_analysis.py
# or: make analysis
```

---

## 📊 Glitch Failure Taxonomy

We track model reliability across 4 targeted game defect categories:

| Category | Typical Defect | Failure Mechanism |
| :--- | :--- | :--- |
| **Clipping** | Character penetrating ground/walls, floating weapons. | Geometry depth ambiguity; subtle mesh penetration missed by global embeddings. |
| **Animation / Pose** | T-pose, A-pose, dislocated joints, broken ragdoll. | Skeletal rig desync; high visual salience when character is prominent. |
| **Texture** | Missing textures (magenta/black checkerboard), UV stretch. | High color contrast; easily flagged by both CLIP and VLMs. |
| **UI / HUD** | Overlapping text strings, missing health icons, corrupted font. | Text readability and 2D overlay occlusion. |

---

## 👥 Group 2 Team Collaboration & Git Workflow

| Team Member | GitHub | CSU Email |
| :--- | :--- | :--- |
| **David Jablonski** | [@denizin42](https://github.com/denizin42) | `david.jablonski@colostate.edu` |
| **James Richardson** | [@RichardsonJC](https://github.com/RichardsonJC) | `james.richardson@colostate.edu` |
| **Chris Mills** | [@chris-mills03](https://github.com/chris-mills03) | `christopher.mills@colostate.edu` |

Please read [CONTRIBUTING.md](CONTRIBUTING.md), [CHANGELOG.md](CHANGELOG.md), [docs/AI_AND_ZENHUB_GUIDE.md](docs/AI_AND_ZENHUB_GUIDE.md), and the [Conductor Track Plan (`conductor/tracks/uise2027_benchmark_and_report_20261025/plan.md`)](conductor/tracks/uise2027_benchmark_and_report_20261025/plan.md) for full collaboration details, active GitHub/ZenHub Issues ([#1–#8](https://github.com/denizin42/spot-the-glitch/issues)), and release notes.

### 🤖 Multi-Agent AI Setup (Claude Code, OpenAI Codex/Copilot, & Gemini) + ZenHub

This repository is configured so every teammate can use their preferred AI coding assistant with zero vendor lock-in:

* **Anthropic Claude Code (`claude`):** Auto-loads [`CLAUDE.md`](CLAUDE.md), [`.claude/settings.json`](.claude/settings.json), and custom slash commands in [`.claude/commands/`](.claude/commands/) (`/project:verify`, `/project:benchmark`, `/project:zenhub-task`).
* **OpenAI Codex / ChatGPT / Copilot (`codex`):** Auto-loads [`AGENTS.md`](AGENTS.md), [`.codex/config.yaml`](.codex/config.yaml), and [`.github/copilot-instructions.md`](.github/copilot-instructions.md).
* **Google Gemini (`gemini`):** Auto-loads [`GEMINI.md`](GEMINI.md) and [`conductor/`](conductor/index.md).
* **Multi-Provider VLM Benchmark:** Supports **OpenAI** (`gpt-4o`, `gpt-4o-mini` via `OpenAIVLMDetector`), **Anthropic Claude** (`claude-3-5-sonnet-latest`, `claude-3-7-sonnet`, `claude-3-5-haiku` via `ClaudeVLMDetector`), **Google Gemini** (`gemini-2.5-flash` via `GeminiVLMDetector`), and **Offline Mock** (`MockVLMDetector`).
* **ZenHub Integration:** Synced with GitHub Issues `#1`–`#8` and [`.github/ISSUE_TEMPLATE/zenhub_task.md`](.github/ISSUE_TEMPLATE/zenhub_task.md). See the step-by-step [Multi-Agent AI & ZenHub Guide (`docs/AI_AND_ZENHUB_GUIDE.md`)](docs/AI_AND_ZENHUB_GUIDE.md).

---

## 📝 Citation & References

- **VideoGameQA-Bench (NeurIPS 2025):** Taesiri et al., *Evaluating Vision-Language Models for Video Game Quality Assurance*.
- **GlitchBench (CVPR 2024):** Taesiri et al., *GlitchBench: Can large multimodal models detect video game glitches?*
- **RefGlitch-Bench (2026):** Barman et al., *A Benchmark for Reference-based Gameplay Glitch Detection with Vision-Language Models*.
