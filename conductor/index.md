# Conductor Project Hub: Spot the Glitch (CS 440 Group 2)

Welcome to the **Conductor** project management and workflow directory for **"Spot the Glitch: Can Vision-Language Models Replace Manual Visual QA in Games?"** (Targeting **ICSE 2027 UISE Workshop**).

## Quick Navigation

- **Product Definition & Research Questions:** [product.md](./product.md)
- **Technology Stack & Architecture:** [tech-stack.md](./tech-stack.md)
- **Engineering & TDD Workflow:** [workflow.md](./workflow.md)
- **Academic Integrity & Product Guidelines:** [product-guidelines.md](./product-guidelines.md)
- **Master Track Registry:** [tracks.md](./tracks.md)
- **Active Track (`uise2027_benchmark_and_report_20261025`):** [Track Hub](./tracks/uise2027_benchmark_and_report_20261025/index.md) | [Specification](./tracks/uise2027_benchmark_and_report_20261025/spec.md) | [Implementation Plan](./tracks/uise2027_benchmark_and_report_20261025/plan.md)

---

## Executive Summary & Current Status (`v0.2.0`)

| Dimension | Status / Details |
| :--- | :--- |
| **Repository** | [`denizin42/spot-the-glitch`](https://github.com/denizin42/spot-the-glitch) |
| **Team Roster (Group 2)** | David Jablonski (`@denizin42`), James Richardson (`@RichardsonJC`), Chris Mills (`@chris-mills03`) |
| **Current SemVer Release** | `v0.2.0` ([CHANGELOG.md](../CHANGELOG.md)) |
| **Primary Notebook** | [`CS440_Group2_Final_Project.ipynb`](../CS440_Group2_Final_Project.ipynb) |
| **Automated Test Suite** | **37 unit/FSM tests** (`pytest` with `--strict-todo` autograder), **9/9 mutants in `MutationTestingHarness`** |
| **Active Conductor Track** | [`uise2027_benchmark_and_report_20261025`](./tracks/uise2027_benchmark_and_report_20261025/index.md) (**In Progress — Phase 1 & 2 Scaffolded, Phase 3–6 Hands-On Issues `#1`–`#8` Active**) |

---

## Active GitHub Issues Roadmap

| Issue | Title & Hands-On Implementation Scope | Labels | Track Phase |
| :--- | :--- | :--- | :--- |
| [#1](https://github.com/denizin42/spot-the-glitch/issues/1) | `[Issue #1 — Datasets & Step 2] Implement dataset loaders/stratified split (base.py, videogameqa.py, refglitch.py) & curate splits` | `dataset`, `status: in-progress` | Phase 3 |
| [#2](https://github.com/denizin42/spot-the-glitch/issues/2) | `[Issue #2 — RQ1 Baseline & Step 3] Implement CLIPFeatureExtractor & CLIPLinearProbeDetector (clip_baseline.py) and run 5%-50% scaling` | `baseline-clip`, `status: ready-to-work` | Phase 3 |
| [#3](https://github.com/denizin42/spot-the-glitch/issues/3) | `[Issue #3 — RQ2 Metrics, Cost & Step 4/5] Implement metrics.py, cost_tracker.py, and prompts.py; benchmark Zero-Shot & Few-Shot VLMs` | `vlm-benchmark`, `status: ready-to-work` | Phase 4 |
| [#4](https://github.com/denizin42/spot-the-glitch/issues/4) | `[Issue #4 — RQ2/RQ3 RefGlitch & Step 4B] Implement Reference-Based clean-vs-glitch prompting and evaluate FPR (< 5% target)` | `vlm-benchmark`, `status: ready-to-work` | Phase 4 |
| [#5](https://github.com/denizin42/spot-the-glitch/issues/5) | `[Issue #5 — RQ3 Taxonomy & Step 6] Implement ErrorAnalyzer.analyze (error_analyzer.py) across 4 glitch categories & audit FP/FN cases` | `error-analysis`, `status: ready-to-work` | Phase 5 |
| [#6](https://github.com/denizin42/spot-the-glitch/issues/6) | `[Issue #6 — FSM Oracle & Step 7] Implement VisualQAOracleFSM (fsm.py), calibrate two-tier thresholds, and pass 9/9 mutation tests` | `fsm-mutation`, `status: ready-to-work` | Phase 5 |
| [#7](https://github.com/denizin42/spot-the-glitch/issues/7) | `[Issue #7 — Notebook & v1.0.0 Artifacts] Execute completed CS440_Group2_Final_Project.ipynb end-to-end and export v1.0.0 figures & LaTeX tables` | `enhancement`, `status: ready-to-work` | Phase 6 |
| [#8](https://github.com/denizin42/spot-the-glitch/issues/8) | `[Issue #8 — Report (NO AI)] Write 100% human-authored CS 440 Final Report & UISE 2027 paper sections in CS440_Group2_Final_Project.ipynb` | `report-human-only`, `status: ready-to-work` | Phase 6 |
