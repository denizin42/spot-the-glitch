# 🎮 "Spot the Glitch": Can Vision-Language Models Replace Manual Visual QA in Games?

[![CI](https://github.com/denizin42/spot-the-glitch/actions/workflows/ci.yml/badge.svg)](https://github.com/denizin42/spot-the-glitch/actions)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/downloads/)
[![Target: UISE 2027](https://img.shields.io/badge/Conference_Target-UISE_2027-purple.svg)](#target-and-research-questions)

> **CS440 Term Project — Group 2**  
> **Target Conference:** UISE 2027 (Undergraduate / UI / Software Engineering Track)  
> **Authors:** David Jablonski ([@denizin42](https://github.com/denizin42)), James Richardson ([@RichardsonJC](https://github.com/RichardsonJC)), Chris Mills ([@chris-mills03](https://github.com/chris-mills03))

---

## 📌 Executive Summary

Manual visual Quality Assurance (QA) is one of the most expensive and time-consuming bottlenecks in modern game development. While automated unit testing effectively verifies game logic and state machines, detecting visual anomalies—such as **mesh clipping**, **broken T-poses**, **missing magenta textures**, and **corrupted HUD elements**—has traditionally required human playtesters.

This project delivers an empirical benchmark evaluating whether modern **multimodal Vision-Language Models (VLMs)** can serve as reliable automated test oracles, comparing them against a fast, lightweight **CLIP linear-probe baseline** trained on small data splits.

### Core Objectives
1. **Model Comparison:** Benchmark zero-shot and few-shot VLM prompting (e.g., Gemini 2.5 Flash, GPT-4o, open Qwen2-VL) against a cheap CLIP feature linear-probe baseline trained on small splits (5%, 10%, 20%), reporting **Accuracy**, **False Positive Rate (FPR)**, and **Inference Cost ($) per image**.
2. **Failure Analysis:** Dissect missed glitches across a 4-part visual anomaly taxonomy (**Clipping**, **Animation/Pose**, **Texture**, **UI**) to pinpoint where VLMs fail as automated test oracles and assess developer alert fatigue.

---

## 🎯 Target and Research Questions (UISE 2027)

* **RQ1 (Detection Competence):** How do state-of-the-art zero-shot and few-shot VLMs compare to a lightweight CLIP linear-probe baseline trained on limited data splits (5%, 10%, 20%)?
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

*Local synthetic fixtures (`data/sample_data/`) are pre-generated so all tests, baselines, and CLI tools run immediately out of the box without requiring multi-gigabyte downloads.*

---

## 🏗️ Repository Architecture

```text
spot-the-glitch/
├── .github/
│   ├── workflows/ci.yml             # Automated CI: linting, pytest, dry-run CLI
│   ├── ISSUE_TEMPLATE/              # Structured bug reports & benchmark experiment logs
│   └── PULL_REQUEST_TEMPLATE.md     # Group 2 peer review checklist
├── configs/
│   ├── default.yaml                 # Global parameters & seed configuration
│   ├── taxonomy.yaml                # 4-category taxonomy rules & keywords
│   └── models/                      # Model & prompt configs (CLIP, Gemini, OpenAI)
├── data/
│   ├── sample_data/                 # Built-in synthetic test fixtures (clipping, T-pose, etc.)
│   └── raw/                         # Raw benchmark dataset storage (gitignored)
├── CS440_Group2_Final_Project.ipynb # Primary end-to-end Jupyter Notebook for Group 2
├── notebooks/
│   └── 01_quickstart_group2.ipynb   # Notebook mirror inside notebooks/
├── outputs/                         # Benchmark evaluation artifacts and JSON reports
├── reports/                         # Figures and raw LaTeX table skeletons
├── scripts/
│   ├── download_datasets.sh         # Dataset acquisition instructions & automation
│   ├── run_clip_baseline.py         # CLIP feature extraction & linear probe CLI
│   ├── run_vlm_benchmark.py         # Multi-model VLM benchmark harness
│   └── run_failure_analysis.py      # Taxonomy failure breakdown & LaTeX table generator
├── src/spot_the_glitch/             # Core Python package
│   ├── analysis/                    # Taxonomy definitions, ErrorAnalyzer, plots & tables
│   ├── datasets/                    # VideoGameQA, GlitchBench, RefGlitch, Sample loaders
│   ├── evaluation/                  # Accuracy, FPR, FNR, F1, CostTracker ($/image)
│   ├── models/                      # CLIP Linear Probe, Gemini, OpenAI, Mock VLM
│   └── utils/                       # Image loading, aspect resizing, base64 encoding
├── tests/                           # Unit & integration test suite (15 passing tests)
├── CONTRIBUTING.md                  # Group 2 branching rules, roles & PR checklist
├── Makefile                         # Developer commands (make test, make baseline, etc.)
└── pyproject.toml                   # PEP 518/621 package specification
```

---

## 📓 Primary Jupyter Notebook Workflow (`CS440_Group2_Final_Project.ipynb`)

The entire project workflow—dataset gallery visualization, CLIP linear-probe scaling (`5%`, `10%`, `20%`, `50%`), zero-shot/few-shot/reference-based VLM evaluation, Cost vs. Accuracy Pareto plots, and the 4-category Failure Taxonomy breakdown—is self-contained inside **[`CS440_Group2_Final_Project.ipynb`](CS440_Group2_Final_Project.ipynb)**.

> **⚠️ CS 440 Academic Integrity & AI Usage Policy:**
> - **Code, Data Pipelines, & Plotting (AI Permitted):** AI assistance may be used for code scaffolding, dataset loaders, model harnesses, and generating charts/tables.
> - **Written Report & Analysis (100% Human-Authored — NO AI):** Per CS 440 course policy, **AI may NOT be used to write the project report**. Inside `CS440_Group2_Final_Project.ipynb`, all narrative interpretation blocks are marked with `✍️ [HUMAN-AUTHORED REPORT SECTION — NO AI]` as empty placeholders for David, James, and Chris to write in their own words.

---

## ⚡ Quick Start

### 1. Clone & Setup Environment

```bash
cd final_project/spot-the-glitch

# Using pip:
pip install -e ".[dev]"

# Or run make:
make install-dev
```

### 2. Run Test Suite

```bash
make test
# or: pytest tests/ -v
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

### 5. Generate Failure Taxonomy Report & Paper Table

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
| **Chris Mills** | [@chris-mills03](https://github.com/chris-mills03) | `143140115+chris-mills03@users.noreply.github.com` |

Please read [CONTRIBUTING.md](CONTRIBUTING.md) for full collaboration details.

1. **Branch Naming:**
   - `feature/<name>` (e.g., `feature/videogameqa-loader`, `feature/clip-probe-vitl14`)
   - `fix/<name>` (e.g., `fix/fpr-calculation`)
2. **Pull Requests:** All changes require a PR into `main` with tests passing in CI.
3. **No Secrets:** Never commit `.env` or personal API keys.

---

## 📝 Citation & References

- **VideoGameQA-Bench (NeurIPS 2025):** Taesiri et al., *Evaluating Vision-Language Models for Video Game Quality Assurance*.
- **GlitchBench (CVPR 2024):** Taesiri et al., *GlitchBench: Can large multimodal models detect video game glitches?*
- **RefGlitch-Bench (2026):** Barman et al., *A Benchmark for Reference-based Gameplay Glitch Detection with Vision-Language Models*.
