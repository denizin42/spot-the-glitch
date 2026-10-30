# Conductor Track Summary: `uise2027_benchmark_and_report_20261025`

> **Project:** Spot the Glitch — Can Vision-Language Models Replace Manual Visual QA in Games?  
> **Target Conference:** ICSE 2027 UISE Workshop  
> **Course & Team:** CS 440 Group 2 — David Jablonski (`@denizin42`), James Richardson (`@RichardsonJC`), Chris Mills (`@chris-mills03`)  
> **Track Status:** In Progress (Phases 1 & 2 Complete `v0.2.0`; Phases 3–6 Open via GitHub Issues `#1`–`#8`)

---

## 1. Conductor Directory Structure

| File | Purpose |
| :--- | :--- |
| [`conductor/index.md`](./index.md) | Central Conductor hub linking product docs, active tracks, and GitHub Issues |
| [`conductor/product.md`](./product.md) | Vision, Research Questions (RQ1, RQ2, RQ3), and Team Roster |
| [`conductor/tech-stack.md`](./tech-stack.md) | Python/PyTorch/OpenCLIP/VLM stack, datasets, FSM Oracle, and Mutation Testing |
| [`conductor/workflow.md`](./workflow.md) | TDD workflow, `.githooks/pre-commit` gates, and SemVer artifact rules |
| [`conductor/product-guidelines.md`](./product-guidelines.md) | CS 440 Academic Integrity Policy (100% Human-Authored Report — NO AI) |
| [`conductor/tracks.md`](./tracks.md) | Master registry of Conductor tracks |
| [`conductor/tracks/uise2027_benchmark_and_report_20261025/spec.md`](./tracks/uise2027_benchmark_and_report_20261025/spec.md) | Track specification & acceptance criteria |
| [`conductor/tracks/uise2027_benchmark_and_report_20261025/plan.md`](./tracks/uise2027_benchmark_and_report_20261025/plan.md) | Living phase-by-phase implementation checklist |
| [`conductor/tracks/uise2027_benchmark_and_report_20261025/metadata.json`](./tracks/uise2027_benchmark_and_report_20261025/metadata.json) | Track metadata & GitHub Issue mappings |

---

## 2. Phase Progress Summary

```mermaid
flowchart LR
    P1["Phase 1: Repo & Core Harness (v0.1.0) ✅"] --> P2["Phase 2: Notebook, SemVer, FSM & Mutation Tests (v0.2.0) ✅"]
    P2 --> P3["Phase 3: Dataset Curation & RQ1 CLIP Probes (#1, #2) ⏳"]
    P3 --> P4["Phase 4: RQ2 VLM Benchmarks & RefGlitch (#3, #4) ⏳"]
    P4 --> P5["Phase 5: RQ3 Taxonomy & FSM Calibration (#5, #6) ⏳"]
    P5 --> P6["Phase 6: v1.0.0 Artifacts & Human Report (#7, #8) ✍️"]
```

---

## 3. GitHub & ZenHub Issues Created for Group 2 (32 Story Points Total — Unassigned & Ready to Work)

| Issue | Title & Hands-On Implementation Scope | Status / Pipeline | Story Points | Labels | Milestone / Phase |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **[#1](https://github.com/denizin42/spot-the-glitch/issues/1)** | `[Issue #1 — Datasets & Step 2] Implement dataset loaders/stratified split (base.py, videogameqa.py, refglitch.py) & curate splits` | 🟡 `status: in-progress` | **3 pts** | `dataset`, `estimate: 3 pts` | Phase 3 |
| **[#2](https://github.com/denizin42/spot-the-glitch/issues/2)** | `[Issue #2 — RQ1 Baseline & Step 3] Implement CLIPFeatureExtractor & CLIPLinearProbeDetector (clip_baseline.py) and run 5%-50% scaling` | 🟢 `status: ready-to-work` | **3 pts** | `baseline-clip`, `estimate: 3 pts` | Phase 3 |
| **[#3](https://github.com/denizin42/spot-the-glitch/issues/3)** | `[Issue #3 — RQ2 Metrics, Cost & Step 4/5] Implement metrics.py, cost_tracker.py, and prompts.py; benchmark Zero-Shot & Few-Shot VLMs` | 🟢 `status: ready-to-work` | **5 pts** | `vlm-benchmark`, `estimate: 5 pts` | Phase 4 |
| **[#4](https://github.com/denizin42/spot-the-glitch/issues/4)** | `[Issue #4 — RQ2/RQ3 RefGlitch & Step 4B] Implement Reference-Based clean-vs-glitch prompting and evaluate FPR (< 5% target)` | 🟢 `status: ready-to-work` | **5 pts** | `vlm-benchmark`, `estimate: 5 pts` | Phase 4 |
| **[#5](https://github.com/denizin42/spot-the-glitch/issues/5)** | `[Issue #5 — RQ3 Taxonomy & Step 6] Implement ErrorAnalyzer.analyze (error_analyzer.py) across 4 glitch categories & audit FP/FN cases` | 🟢 `status: ready-to-work` | **3 pts** | `error-analysis`, `estimate: 3 pts` | Phase 5 |
| **[#6](https://github.com/denizin42/spot-the-glitch/issues/6)** | `[Issue #6 — FSM Oracle & Step 7] Implement VisualQAOracleFSM (fsm.py), calibrate two-tier thresholds, and pass 9/9 mutation tests` | 🟢 `status: ready-to-work` | **3 pts** | `fsm-mutation`, `estimate: 3 pts` | Phase 5 |
| **[#7](https://github.com/denizin42/spot-the-glitch/issues/7)** | `[Issue #7 — Notebook & v1.0.0 Artifacts] Execute completed CS440_Group2_Final_Project.ipynb end-to-end and export v1.0.0 figures & LaTeX tables` | 🟢 `status: ready-to-work` | **2 pts** | `enhancement`, `estimate: 2 pts` | Phase 6 |
| **[#8](https://github.com/denizin42/spot-the-glitch/issues/8)** | `[Issue #8 — Report (NO AI)] Write 100% human-authored CS 440 Final Report & UISE 2027 paper sections in CS440_Group2_Final_Project.ipynb` | 🟢 `status: ready-to-work` | **8 pts** | `report-human-only`, `estimate: 8 pts` | Phase 6 |

---

## 4. Multi-Agent AI (Claude Code, OpenAI, Gemini) & ZenHub Integration

* **Vendor-Neutral Multi-Agent Setup:** Teammates can work on any issue using **Anthropic Claude Code** ([`CLAUDE.md`](../CLAUDE.md), `.claude/commands/`), **OpenAI Codex / ChatGPT / Copilot** ([`AGENTS.md`](../AGENTS.md), `.codex/config.yaml`, `.github/copilot-instructions.md`), or **Google Gemini** ([`GEMINI.md`](../GEMINI.md)).
* **ZenHub Board Sync:** Issues `#1`–`#8` and [PR #9](https://github.com/denizin42/spot-the-glitch/pull/9) are tracked on the ZenHub board. Use `Connects to #<id>` or `Closes #<id>` in PR descriptions to automatically transition ZenHub cards across *Backlog → In Progress → Review/QA → Done*. See [`docs/AI_AND_ZENHUB_GUIDE.md`](../docs/AI_AND_ZENHUB_GUIDE.md).
