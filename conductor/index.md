# Conductor Project Hub: Spot the Glitch (CS 440 Group 2)

Welcome to the **Conductor** project management and workflow directory for **"Spot the Glitch: Can Vision-Language Models Replace Manual Visual QA in Games?"** (Targeting **ICSE 2027 UISE Workshop**).

## Quick Navigation

- **Product Definition & Research Questions:** [product.md](./product.md)
- **Technology Stack & Architecture:** [tech-stack.md](./tech-stack.md) | [docs/ARCHITECTURE.md](../docs/ARCHITECTURE.md)
- **Engineering & TDD Workflow:** [workflow.md](./workflow.md)
- **Academic Integrity & Product Guidelines:** [product-guidelines.md](./product-guidelines.md)
- **Master Track Registry:** [tracks.md](./tracks.md)
- **Track 1 (Core Harness — Done):** [`uise2027_benchmark_and_report_20261025`](./tracks/uise2027_benchmark_and_report_20261025/index.md)
- **Track 2 (Live Runs & `v1.0.0` Release — In Progress):** [`live_experiments_and_v1_release_20261126`](./tracks/live_experiments_and_v1_release_20261126/index.md)
- **Track 3 (Final Report & Canvas Submission — Open):** [`final_submission_and_report_20261126`](./tracks/final_submission_and_report_20261126/index.md)

---

## Executive Summary & Current Status (`v1.0.0`)

| Dimension | Status / Details |
| :--- | :--- |
| **Repository** | [`denizin42/spot-the-glitch`](https://github.com/denizin42/spot-the-glitch) |
| **Team Roster (Group 2)** | David Jablonski (`@denizin42`), James Richardson (`@RichardsonJC`), Chris Mills (`@chris-mills03`) |
| **Current SemVer Release** | `v1.0.0` ([CHANGELOG.md](../CHANGELOG.md)) |
| **Primary Notebook** | [`CS440_Group2_Final_Project.ipynb`](../CS440_Group2_Final_Project.ipynb) |
| **Automated Test Suite** | **85 passing tests** (`pytest`), **9/9 mutants killed (100%)**, **11 validated Mermaid diagrams** |
| **Active Tracks** | Track 2 (`live_experiments_and_v1_release_20261126`) & Track 3 (`final_submission_and_report_20261126`) |

---

## GitHub Issues Roadmap

| Issue | Status | Title & Scope | Track |
| :--- | :---: | :--- | :--- |
| [#1](https://github.com/denizin42/spot-the-glitch/issues/1) | Closed | Dataset loaders, static-image filtering & stratified split (`base.py`, `filtering.py`, `videogameqa.py`, `refglitch.py`) | Track 1 |
| [#2](https://github.com/denizin42/spot-the-glitch/issues/2) | Closed | `CLIPFeatureExtractor` & `CLIPLinearProbeDetector` scaling (`5%`–`50%`) | Track 1 |
| [#3](https://github.com/denizin42/spot-the-glitch/issues/3) | Closed | `metrics.py`, `cost_tracker.py`, `prompts.py`, and VLM evaluation | Track 1 |
| [#4](https://github.com/denizin42/spot-the-glitch/issues/4) | Closed | Reference-based prompting & FPR evaluation | Track 1 |
| [#5](https://github.com/denizin42/spot-the-glitch/issues/5) | Closed | `ErrorAnalyzer.analyze` & GlitchBench 4-category RQ3 taxonomy breakdown | Track 1 / 2 |
| [#6](https://github.com/denizin42/spot-the-glitch/issues/6) | Closed | `VisualQAOracleFSM` two-tier triage & 9/9 mutation score | Track 1 |
| [#7](https://github.com/denizin42/spot-the-glitch/issues/7) | Closed | SemVer `v1.0.0` bump, notebook execution & artifact export | Track 1 / 2 |
| [#8](https://github.com/denizin42/spot-the-glitch/issues/8) | Open | **✍️ 100% Human-Authored Final Report (NO AI)** & Canvas submission (due Nov 28, 2026 1:59 AM) | Track 3 |
