# 🎮 "Spot the Glitch": Can Vision-Language Models Replace Manual Visual QA in Games?

[![CI](https://github.com/denizin42/spot-the-glitch/actions/workflows/ci.yml/badge.svg)](https://github.com/denizin42/spot-the-glitch/actions)
[![Version: v1.3.0](https://img.shields.io/badge/version-v1.3.0-green.svg)](CHANGELOG.md)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/downloads/)
[![Target: UISE 2027](https://img.shields.io/badge/Conference_Target-UISE_2027-purple.svg)](#target-and-research-questions-uise-2027)

> **CS440 Term Project — Group 2**  
> **GitHub Repository:** [https://github.com/denizin42/spot-the-glitch](https://github.com/denizin42/spot-the-glitch)  
> **Target Conference:** UISE 2027 (ICSE Workshop on User Interface & Automated Software Engineering)  
> **Authors:** David Jablonski ([@denizin42](https://github.com/denizin42)), James Richardson ([@RichardsonJC](https://github.com/RichardsonJC)), Chris Mills ([@chris-mills03](https://github.com/chris-mills03))  
> **Release History:** See [CHANGELOG.md](CHANGELOG.md) (follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/) & [SemVer](https://semver.org/))

---

## 🚀 How to Run the Project (Jupyter Notebook — Start Here)

Everything required to reproduce our results is self-contained inside **[`CS440_Group2_Final_Project.ipynb`](CS440_Group2_Final_Project.ipynb)** and runs out of the box with **zero API keys (`$0.00`)**:

```bash
# 1. Create a virtual environment and install all dependencies from requirements.txt
python3 -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt

# 2. Launch the primary Jupyter Notebook (or open it directly in VS Code with the .venv kernel)
jupyter lab CS440_Group2_Final_Project.ipynb
```

3. Click **Kernel → Restart & Run All** inside `CS440_Group2_Final_Project.ipynb`:
   - **No API keys required (`$0.00`):** Saved `v1.3.0` predictions for `gemini-3.8-flash`, `gpt-6-luna`, and `claude-sonnet-5-5` are included in `outputs/` and automatically replay via `SavedEvalReplayDetector` when `.env` keys are unset (or when `USE_LIVE_* = False` in Step 4B).
   - **Optional live API mode:** Copy `.env.example` to `.env`, add `GEMINI_API_KEY`, `OPENAI_API_KEY`, and/or `ANTHROPIC_API_KEY`, and set the matching `USE_LIVE_* = True` in Step 4B.
   - **Optional dataset download:** Built-in synthetic fixtures (`data/sample_data/`) work offline immediately; full public HuggingFace datasets (`VideoGameQA-Bench` & `GlitchBench`) can be downloaded via `bash scripts/download_datasets.sh && python3 scripts/filter_datasets.py --apply`.
   - **Optional test verification:** Run `PYTHONPATH=src pytest tests/` (135 passing tests, 9/9 mutants killed).

---

## 📌 Overview

`spot-the-glitch` is the benchmark harness, dataset pipeline, and test-oracle codebase for CS 440 Group 2. It evaluates CLIP linear probes and Vision-Language Model (VLM) prompting workflows across gameplay screenshot datasets and exports versioned metrics, plots, and LaTeX tables.

### Core Objectives

1. **Model Comparison:** Benchmark zero-shot, few-shot, and reference-based VLM prompting (e.g., Gemini 2.5 Flash / Flash-Lite, GPT-4o-mini, Claude 3.5 Sonnet) against a local CLIP ViT-B/32 linear-probe baseline trained on small splits (`5%`, `10%`, `20%`, `50%`), reporting **Accuracy**, **False Positive Rate (FPR)**, **F1**, and **Inference Cost ($) per 1k images**.
2. **Failure Analysis:** Dissect missed glitches across a 4-part visual anomaly taxonomy (**Clipping**, **Animation/Pose**, **Texture**, **UI**) using balanced GlitchBench (`21 × 4 = 84` samples) and VideoGameQA-Bench (`1,686` frames) evaluations to pinpoint VLM blind spots and developer alert fatigue.
3. **Formal QA Test Oracle & Mutation Verification:** Model the two-tier verification workflow as a deterministic **Finite State Machine (`VisualQAOracleFSM`)** with alert-fatigue confidence gating, backed by a **Fault-Injection Mutation Testing Suite** achieving a **100% mutation score (9/9 mutants killed)**.

---

## 📚 Technical Documentation (`docs/`)

Detailed system design, API references, and Mermaid architecture diagrams live in [`docs/`](docs/README.md):

- **[Documentation Hub (`docs/README.md`)](docs/README.md)** — High-level end-to-end pipeline overview and doc index
- **[Architecture & Class Diagrams (`docs/ARCHITECTURE.md`)](docs/ARCHITECTURE.md)** — Package dependency graph, dataset/detector class hierarchies, and full module reference
- **[Datasets & Sampling (`docs/DATASETS.md`)](docs/DATASETS.md)** — VideoGameQA-Bench, GlitchBench (`glitch-type` 4-category export), RefGlitch, filtering, and anti-leakage samplers
- **[Models & Evaluation Pipeline (`docs/MODELS_AND_EVALUATION.md`)](docs/MODELS_AND_EVALUATION.md)** — CLIP baseline, Gemini REST + 640px JPEG compression, concurrent `BenchmarkEvaluator`, JSONL checkpoint resume, `run_tag` isolation, `CostTracker`, and MLflow tracking/tracing
- **[Results, Reproduction & Interpretation Guide (`docs/RESULTS_AND_INTERPRETATION.md`)](docs/RESULTS_AND_INTERPRETATION.md)** — Teammate quick-reference for inspecting saved `v1.3.0` (plus `v1.2.0` / `v1.1.0`) results (`make mlflow-ui`), metric formulas, verified tables, and figure-to-RQ mapping
- **[Visual QA Oracle FSM & QA Gates (`docs/ORACLE_FSM_AND_QA.md`)](docs/ORACLE_FSM_AND_QA.md)** — `VisualQAOracleFSM` state transitions, alert-fatigue decision flow, 9-mutant catalog, and CI pipeline
- **[Multi-Agent AI & ZenHub Guide (`docs/AI_AND_ZENHUB_GUIDE.md`)](docs/AI_AND_ZENHUB_GUIDE.md)** — Claude Code, Codex/Copilot, Gemini CLI, and ZenHub setup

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
Raw GlitchBench Parquet shards retain `glitch-type` and `game` metadata across all 4 RQ3 taxonomy categories (only free-text `description` is withheld); use `export_glitchbench_category_labels()` (invoked automatically in Notebook Step 6) to generate `data/processed/filtered_images/glitchbench/labels.json`. Because GlitchBench contains glitched frames only, use it for **per-category recall (RQ3)** rather than binary FPR/accuracy.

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
│   ├── default.yaml                 # Global parameters, SemVer (1.3.0), & seed configuration
│   ├── taxonomy.yaml                # 4-category taxonomy rules & keywords
│   └── models/                      # Model & prompt configs (CLIP, Gemini, OpenAI)
├── data/
│   ├── sample_data/                 # Built-in synthetic test fixtures (clipping, T-pose, etc.)
│   ├── processed/filtered_images/   # Filtered static-image datasets (gitignored)
│   └── raw/                         # Raw benchmark dataset storage (gitignored)
├── docs/                            # Technical documentation with Mermaid 12.0.0 diagrams
│   ├── README.md                    # Documentation hub & end-to-end pipeline overview
│   ├── ARCHITECTURE.md              # Module dependency graph & class hierarchies
│   ├── DATASETS.md                  # Dataset filtering, taxonomy mapping & sampling strategy
│   ├── MODELS_AND_EVALUATION.md     # CLIP/VLM wrappers, checkpointing & cost tracking
│   ├── RESULTS_AND_INTERPRETATION.md # Verified multi-model tables, metric glossary & ablation log
│   ├── ORACLE_FSM_AND_QA.md         # VisualQAOracleFSM, mutation catalog & CI gates
│   └── AI_AND_ZENHUB_GUIDE.md       # Multi-agent AI & ZenHub collaboration guide
├── CS440_Group2_Final_Project.ipynb # Primary end-to-end Jupyter Notebook for Group 2
├── notebooks/
│   └── 01_quickstart_group2.ipynb   # Synchronized notebook mirror inside notebooks/
├── outputs/                         # SemVer-tagged evaluation JSONs & .ckpt_*.jsonl checkpoints
├── reports/
│   ├── figures/                     # SemVer-tagged figures (v1.0.0–v1.3.0_*.png)
│   ├── paper/                       # Prose-free IEEEtran LaTeX template (main.tex) for human authoring
│   └── tables/                      # SemVer-tagged UISE 2027 LaTeX tables (v1.0.0–v1.3.0_*.tex)
├── scripts/
│   ├── filter_datasets.py           # Static-image dataset filter & storage report
│   ├── download_datasets.sh         # Dataset acquisition instructions & automation
│   ├── lint_and_check.py            # Pre-commit static code checker, SemVer & AI-report guard
│   ├── run_clip_baseline.py         # CLIP feature extraction & linear probe CLI
│   ├── run_vlm_benchmark.py         # Multi-model VLM benchmark harness
│   ├── run_failure_analysis.py      # Taxonomy failure breakdown & LaTeX table generator
│   ├── run_mutation_tests.py        # Fault-injection mutation testing CLI runner
│   └── sync_github_issues.sh        # Syncs GitHub Issues #1-#8 with hands-on TODO roadmap
├── src/spot_the_glitch/             # Core Python package (v1.3.0)
│   ├── analysis/                    # Taxonomy definitions, ErrorAnalyzer, plots & SemVer exporters
│   ├── datasets/                    # VideoGameQA, GlitchBench, RefGlitch, Sample loaders & filter
│   ├── evaluation/                  # Metrics, CostTracker, Evaluator, VisualQAOracleFSM, Mutation
│   ├── models/                      # CLIP/SigLIP Linear Probe, BaseVLMDetector, Gemini, OpenAI, Claude, Mock
│   └── utils/                       # Image utilities & static code/hygiene checker
├── tests/                           # Unit, FSM, linter, & mutation test suite (132 passing tests)
│   └── conftest.py                  # Supports --strict-todo verification mode
├── CHANGELOG.md                     # Keep a Changelog & SemVer release notes
├── CONTRIBUTING.md                  # Group 2 branching rules, roles & PR checklist
├── Makefile                         # Developer commands (make test, make lint, make mutation-test)
└── pyproject.toml                   # PEP 518/621 package specification
```

---

## 📓 Primary Jupyter Notebook Workflow (`CS440_Group2_Final_Project.ipynb`)

The entire project workflow—dataset gallery visualization, CLIP linear-probe scaling (`5%`, `10%`, `20%`, `50%`), zero-shot/few-shot/reference-based VLM evaluation, Cost vs. Accuracy Pareto plots, the 4-category Failure Taxonomy breakdown, FSM Oracle trace inspection, and Mutation Testing verification—is self-contained inside **[`CS440_Group2_Final_Project.ipynb`](CS440_Group2_Final_Project.ipynb)**.

### 🛠️ Implementation Status (`Issues #1–#8`)

Core algorithmic modules (`Issues #1–#7`, `#29`, `#30`) are implemented and verified with **132 passing tests (92% coverage)** via `PYTHONPATH=src pytest tests/`. Only Track 3 deliverables (**Issue #8** human-authored report, **#31** video, **#32** submission zip) remain open:

| Issue | Status | Notebook Step | Core Modules | Verification Command |
| :--- | :---: | :--- | :--- | :--- |
| **[#1](https://github.com/denizin42/spot-the-glitch/issues/1)** | Done | **Step 2** | `datasets/base.py`, `filtering.py`, `videogameqa.py`, `glitchbench.py`, `refglitch.py` | `PYTHONPATH=src pytest tests/test_datasets.py tests/test_filtering.py` |
| **[#2](https://github.com/denizin42/spot-the-glitch/issues/2)** | Done | **Step 3 (RQ1)** | `models/clip_baseline.py` (`extract_features`, `fit`, `predict`) | `PYTHONPATH=src pytest tests/test_clip_baseline.py` |
| **[#3](https://github.com/denizin42/spot-the-glitch/issues/3)** | Done | **Step 4 & 5 (RQ2)** | `evaluation/metrics.py`, `cost_tracker.py`, `models/prompts.py`, `models/vlm_gemini.py` | `PYTHONPATH=src pytest tests/test_metrics.py tests/test_prompts.py tests/test_vlm_providers.py` |
| **[#4](https://github.com/denizin42/spot-the-glitch/issues/4)** | Done | **Step 4B (RQ2/RQ3)** | `models/prompts.py` & `evaluation/evaluator.py` (concurrency, checkpoints, `run_tag`) | `PYTHONPATH=src pytest tests/test_prompts.py tests/test_evaluator.py` |
| **[#5](https://github.com/denizin42/spot-the-glitch/issues/5)** | Done | **Step 6 (RQ3)** | `analysis/error_analyzer.py` & GlitchBench 4-category RQ3 recall | `PYTHONPATH=src pytest tests/test_error_analyzer.py tests/test_taxonomy.py` |
| **[#6](https://github.com/denizin42/spot-the-glitch/issues/6)** | Done | **Step 7 (Oracle)** | `evaluation/fsm.py` (`VisualQAOracleFSM.trigger`, `process_sample`) | `PYTHONPATH=src pytest tests/test_fsm.py tests/test_mutation.py && make mutation-test` |
| **[#7](https://github.com/denizin42/spot-the-glitch/issues/7)** | Done | **Step 7B (`v1.0.0`)** | SemVer `v1.0.0` alignment, escaped LaTeX table & figure exports | `make lint && PYTHONPATH=src pytest tests/ --strict-todo` |
| **[#8](https://github.com/denizin42/spot-the-glitch/issues/8)** | Open | **Report Sections** | **✍️ 100% Human-Authored Report (NO AI)** in `CS440_Group2_Final_Project.ipynb` | Verified by `check_notebook_academic_integrity` |

---

## 🏷️ Semantic Versioning on Generated Artifacts (`v1.3.0`)

All evaluation JSON files, figures, and LaTeX tables generated by the pipeline or Jupyter Notebook are automatically prefixed with the active semantic version (`spot_the_glitch.__version__ == "1.3.0"` -> `v1.3.0`) so experimental runs remain traceable across releases (preserving `v1.0.0`, `v1.1.0`, and `v1.2.0` artifacts alongside `v1.3.0`):

- **Evaluation JSON Reports & Checkpoints (`outputs/`):**
  - `outputs/eval_v1.3.0_<model>_<paradigm>.json` (VideoGameQA-Bench RQ1/RQ2 runs; records all evaluated `sample_id`s, predictions, metrics, and cost)
  - `outputs/eval_v1.3.0_glitchbench_<model>_<paradigm>.json` (GlitchBench RQ3 4-category runs via `run_tag="glitchbench"`)
  - `outputs/.ckpt_v1.3.0_<run_tag>_<model>_<paradigm>.jsonl` (per-sample resumable checkpoints for live VLM runs)
  - *(Historical `v1.0.0`, `v1.1.0`, and `v1.2.0` artifacts remain preserved alongside `v1.3.0` for cross-release comparison.)*
- **Publication Figures (`reports/figures/`):**
  - `reports/figures/v1.3.0_dataset_gallery.png`
  - `reports/figures/v1.3.0_rq1_clip_probe_scaling.png`
  - `reports/figures/v1.3.0_rq2_model_comparison.png`
  - `reports/figures/v1.3.0_rq2_cost_vs_accuracy_pareto.png`
  - `reports/figures/v1.3.0_rq3_taxonomy_recall.png`
  - `reports/figures/v1.3.0_tuning_progression.png`, `v1.3.0_all_vs_all_matrix.png`, `v1.3.0_fsm_triage_and_matrix.png`
- **UISE 2027 LaTeX Tables (`reports/tables/`):**
  - `reports/tables/v1.3.0_uise_benchmark_table.tex` (with automatic LaTeX escaping for `%`, `_`, `&`)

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

1. **SemVer Alignment Check:** Verifies `pyproject.toml`, `configs/default.yaml`, and `spot_the_glitch.__version__` match (`1.3.0`).
2. **AST Syntax & Secret Hygiene Check:** Parses all Python files in `src/`, `tests/`, and `scripts/` and scans against accidental API key leaks.
3. **Academic Integrity Guard:** Verifies `CS440_Group2_Final_Project.ipynb` retains all `✍️ [HUMAN-AUTHORED REPORT SECTION — NO AI]` placeholders.
4. **Ruff Linter & Pytest Suite:** Runs `ruff check` and the full **132-test `pytest` suite** (`PYTHONPATH=src pytest tests/`, `92%` coverage — including FSM, mutation, Makefile, MLflow tracking/tracing, saved-eval replay, packaging, provider stubs, SigLIP/CLIP, and notebook symbol checks).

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
cd spot-the-glitch
pip install -e ".[dev]"
make hooks
```

### 2. Run Full Test Suite (Unit + FSM + Mutation + Linter)

```bash
make lint
make test
make mutation-test
```

### 3. Inspect Saved Results & GenAI Traces Locally (No API Key Needed)

```bash
make mlflow-ui
# Open http://127.0.0.1:5000/#/experiments/1/runs (or /overview?workflowType=genai)
```

See [`docs/RESULTS_AND_INTERPRETATION.md`](docs/RESULTS_AND_INTERPRETATION.md) for the complete figure-to-RQ map, metric glossary, and verified `v1.3.0` (`v1.2.0` / `v1.1.0`) tables.

### 4. Run CLIP Linear-Probe Baseline (Small Split: 20%)

```bash
python3 scripts/run_clip_baseline.py --split 0.20
# or: make baseline
```

### 5. Run VLM Benchmark (Offline Mock or Live API)

```bash
# Offline simulation (no API keys required):
python3 scripts/run_vlm_benchmark.py --mock --model mock-vlm --paradigm zero-shot

# Live Gemini VLM (requires GEMINI_API_KEY in .env):
python3 scripts/run_vlm_benchmark.py --model gemini-3.8-flash --paradigm zero-shot
```

> **Dataset Split & Sample Alignment (`1,686 → 843 / 843 → 150`):** `VideoGameQA-Bench` contains `1,686` filtered static frames, split 50/50 (`stratified_split(train_ratio=0.50, random_seed=42)`) into `843` training frames (`train_pool`) and `843` held-out evaluation frames (`eval_samples`, zero overlap). Live VLM runs evaluate a stratified `150`-frame held-out slice (`VLM_EVAL_LIMIT = 150`, `71` clean / `79` glitched, `random_seed=42`; set `None` for all `843`), and every CLIP, SigLIP, Gemini, OpenAI, and Two-Tier FSM comparison is aligned to those **exact same `150` held-out `sample_id`s** (persisted in `outputs/eval_v*.json`).

### 5B. Switching Between Live APIs, Cached Replay (`$0.00`), and Offline Mock

In [`CS440_Group2_Final_Project.ipynb`](CS440_Group2_Final_Project.ipynb) **Step 4B (Cell 10)**, each VLM provider is controlled by its `USE_LIVE_*` flag and its `.env` API key:

1. **Configure API keys (only needed for live API calls):**
   ```bash
   cp .env.example .env
   ```
   Open `.env` and uncomment/set only the provider key(s) you want to query live (`GEMINI_API_KEY`, `OPENAI_API_KEY`, and/or `ANTHROPIC_API_KEY`). Keep unused keys commented out (placeholder `your_*_here` values are automatically treated as unset).
2. **Toggle provider flags in Step 4B (Cell 10):**
   ```python
   USE_LIVE_GEMINI = True   # GeminiVLMDetector  ("gemini-3.8-flash")
   USE_LIVE_OPENAI = True   # OpenAIVLMDetector  ("gpt-6-luna")
   USE_LIVE_CLAUDE = True   # ClaudeVLMDetector  ("claude-sonnet-5-5")
   ```
3. **How each provider resolves automatically at runtime:**

| `USE_LIVE_*` Flag | Valid API Key in `.env`? | Saved Files in `outputs/`? | What Runs | API Cost |
| :---: | :---: | :---: | :--- | :---: |
| `True` | **Yes** | Any | **Live API** (resumes existing `.ckpt_v1.3.0_*.jsonl` so completed frames are not re-billed) | Paid (new frames only) |
| `False` *(or `True`)* | **No** *(or `USE_LIVE_* = False`)* | **Yes** (`eval_v1.3.0_*.json` or `.ckpt_v1.3.0_*.jsonl`) | **Cached Replay** via `SavedEvalReplayDetector` (exact teammate predictions, tokens & costs) | **`$0.00`** |
| Any | **No** | **No** (for all providers) | **Offline Mock** via deterministic `MockVLMDetector` | **`$0.00`** |

> **Tip (Zero-Cost Full Reproduction):** To reproduce every chart, LaTeX table, RQ3 matrix, and Step 7A FSM result using the team's saved `v1.3.0` checkpoints (`gemini-3.8-flash`, `gpt-6-luna`, `claude-sonnet-5-5`) with **zero API keys**, simply set `USE_LIVE_GEMINI = False`, `USE_LIVE_OPENAI = False`, `USE_LIVE_CLAUDE = False` (or leave `.env` unset) and run the notebook! Live runs automatically use REST transport, 640px JPEG compression, `VLM_MAX_WORKERS = 6`, stratified capping (`VLM_EVAL_LIMIT = 150`), and per-sample JSONL checkpointing (`VLM_RESUME_CHECKPOINT = True`).

> **⚠️ CS 440 Academic Integrity & AI Usage Policy:** Per CS 440 course policy, **AI may NOT be used to write the project report**. All narrative interpretation blocks in `CS440_Group2_Final_Project.ipynb` are isolated as `✍️ [HUMAN-AUTHORED REPORT SECTION — NO AI]` placeholders enforced by `check_notebook_academic_integrity`.

### 6. Generate Failure Taxonomy Report & SemVer Paper Table

```bash
python3 scripts/run_failure_analysis.py
# or: make analysis
```

---

## 📊 Glitch Taxonomy Schema

[`configs/taxonomy.yaml`](configs/taxonomy.yaml) and [`src/spot_the_glitch/analysis/taxonomy.py`](src/spot_the_glitch/analysis/taxonomy.py) define four target defect enum keys used by `ErrorAnalyzer`:

| Enum Key | Display Name |
| :--- | :--- |
| `clipping` | Clipping / Geometry Penetration |
| `animation_pose` | Animation / Skeleton / Pose |
| `texture` | Texture / Material / Shading |
| `ui` | UI / HUD Artifacts |

---

## 👥 Group 2 Team Collaboration & Git Workflow

| Team Member | GitHub | CSU Email |
| :--- | :--- | :--- |
| **David Jablonski** | [@denizin42](https://github.com/denizin42) | `david.jablonski@colostate.edu` |
| **James Richardson** | [@RichardsonJC](https://github.com/RichardsonJC) | `james.richardson@colostate.edu` |
| **Chris Mills** | [@chris-mills03](https://github.com/chris-mills03) | `christopher.mills@colostate.edu` |

Please read [TEAM_ONBOARDING.md](TEAM_ONBOARDING.md), [CONTRIBUTING.md](CONTRIBUTING.md), [docs/RESULTS_AND_INTERPRETATION.md](docs/RESULTS_AND_INTERPRETATION.md), [CHANGELOG.md](CHANGELOG.md), [docs/AI_AND_ZENHUB_GUIDE.md](docs/AI_AND_ZENHUB_GUIDE.md), and the [Conductor Track Registry (`conductor/tracks.md`)](conductor/tracks.md) for full onboarding instructions, active GitHub/ZenHub Issues ([#1–#8, #29–#32](https://github.com/denizin42/spot-the-glitch/issues)), and release notes.

### 🤖 Multi-Agent AI Setup (Claude Code, OpenAI Codex/Copilot, & Gemini) + ZenHub

This repository is configured so every teammate can use their preferred AI coding assistant with zero vendor lock-in:

* **Anthropic Claude Code (`claude`):** Auto-loads [`CLAUDE.md`](CLAUDE.md), [`.claude/settings.json`](.claude/settings.json), and custom slash commands in [`.claude/commands/`](.claude/commands/) (`/project:verify`, `/project:benchmark`, `/project:zenhub-task`).
* **OpenAI Codex / ChatGPT / Copilot (`codex`):** Auto-loads [`AGENTS.md`](AGENTS.md), [`.codex/config.yaml`](.codex/config.yaml), and [`.github/copilot-instructions.md`](.github/copilot-instructions.md).
* **Google Gemini (`gemini`):** Auto-loads [`GEMINI.md`](GEMINI.md) and [`conductor/`](conductor/index.md).
* **Multi-Provider VLM & Local Vision Benchmark:** Supports **OpenAI** (`gpt-6-luna`, `gpt-5-mini`, `gpt-4.1-mini`, `gpt-4o-mini`, `gpt-4o` via `OpenAIVLMDetector`), **Anthropic Claude** (`claude-3-5-sonnet-latest`, `claude-3-7-sonnet`, `claude-3-5-haiku` via `ClaudeVLMDetector`), **Google Gemini** (`gemini-3.8-flash` / `gemini-2.5-flash-lite` via `GeminiVLMDetector`), **Local Linear Probes** (`openai/clip-vit-base-patch32` & `google/siglip-base-patch16-224` via `CLIPLinearProbeDetector`), and **Offline Mock** (`MockVLMDetector`).
* **ZenHub Integration:** Synced with GitHub Issues `#1`–`#8`, `#29`–`#32` and [`.github/ISSUE_TEMPLATE/zenhub_task.md`](.github/ISSUE_TEMPLATE/zenhub_task.md). See the step-by-step [Multi-Agent AI & ZenHub Guide (`docs/AI_AND_ZENHUB_GUIDE.md`)](docs/AI_AND_ZENHUB_GUIDE.md).

---

## 📝 Citation & References

- **VideoGameQA-Bench (NeurIPS 2025):** Taesiri et al., *Evaluating Vision-Language Models for Video Game Quality Assurance*.
- **GlitchBench (CVPR 2024):** Taesiri et al., *GlitchBench: Can large multimodal models detect video game glitches?*
- **RefGlitch-Bench (2026):** Barman et al., *A Benchmark for Reference-based Gameplay Glitch Detection with Vision-Language Models*.
