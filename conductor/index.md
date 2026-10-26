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
| **Automated Test Suite** | **30/30 passing** (`pytest`), **9/9 mutants killed (100.0% mutation score)** |
| **Active Conductor Track** | [`uise2027_benchmark_and_report_20261025`](./tracks/uise2027_benchmark_and_report_20261025/index.md) (**In Progress — Phase 1 & 2 Complete, Phase 3–6 Open**) |

---

## Active GitHub Issues Roadmap

| Issue | Title | Labels | Track Phase |
| :--- | :--- | :--- | :--- |
| [#1](https://github.com/denizin42/spot-the-glitch/issues/1) | `[Dataset] Acquire, curate, and verify VideoGameQA-Bench, GlitchBench, and RefGlitch-Bench evaluation splits` | `dataset`, `enhancement` | Phase 3 |
| [#2](https://github.com/denizin42/spot-the-glitch/issues/2) | `[RQ1 Baseline] Run CLIP Linear-Probe scaling experiments (5%, 10%, 20%, 50% splits) on gameplay datasets` | `baseline-clip`, `enhancement` | Phase 3 |
| [#3](https://github.com/denizin42/spot-the-glitch/issues/3) | `[RQ2 Benchmark] Execute Zero-Shot & Few-Shot VLM evaluations (Gemini 2.5 Flash, GPT-4o, Qwen2-VL) and track $/1k image costs` | `vlm-benchmark`, `enhancement` | Phase 4 |
| [#4](https://github.com/denizin42/spot-the-glitch/issues/4) | `[RQ2/RQ3 Benchmark] Evaluate Reference-Based (RefGlitch) clean-vs-glitch paired prompting to reduce False Positive Rate (< 5%)` | `vlm-benchmark`, `error-analysis` | Phase 4 |
| [#5](https://github.com/denizin42/spot-the-glitch/issues/5) | `[RQ3 Taxonomy] Run 4-category Failure Taxonomy analysis (Clipping, Animation/Pose, Texture, UI) and inspect false negatives` | `error-analysis`, `enhancement` | Phase 5 |
| [#6](https://github.com/denizin42/spot-the-glitch/issues/6) | `[Oracle & QA] Tune VisualQAOracleFSM two-tier CLIP->VLM escalation thresholds and expand mutation test coverage` | `fsm-mutation`, `enhancement` | Phase 5 |
| [#7](https://github.com/denizin42/spot-the-glitch/issues/7) | `[Notebook & Artifacts] Execute CS440_Group2_Final_Project.ipynb on full benchmark dataset and export v1.0.0 SemVer figures & LaTeX tables` | `enhancement`, `documentation` | Phase 6 |
| [#8](https://github.com/denizin42/spot-the-glitch/issues/8) | `[Report — NO AI] Write human-authored CS 440 Final Report & UISE 2027 paper sections (RQ1, RQ2, RQ3, Discussion & Conclusion)` | `report-human-only`, `documentation` | Phase 6 |
