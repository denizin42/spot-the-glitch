# Implementation Plan: `uise2027_benchmark_and_report_20261025`

> **Legend:** `[x]` Completed | `[~]` In Progress | `[ ]` To Do

---

## Phase 1: Repository Scaffolding, Core Harness & Collaborator Onboarding (`v0.1.0`) — COMPLETED
- [x] Scaffold `spot-the-glitch` Python package (`datasets`, `models`, `evaluation`, `analysis`, `utils`).
- [x] Implement synthetic fixtures (`data/sample_data/`) and loaders for `VideoGameQA`, `GlitchBench`, and `RefGlitch`.
- [x] Implement `CLIPLinearProbeDetector`, `GeminiVLMDetector`, `OpenAIVLMDetector`, and deterministic `MockVLMDetector`.
- [x] Implement `calculate_metrics` (Accuracy, FPR, FNR, Precision, Recall, Specificity, F1), `CostTracker`, and `ErrorAnalyzer`.
- [x] Configure `denizin42/spot-the-glitch` GitHub repository and invite Group 2 teammates **James Richardson** (`@RichardsonJC`) and **Chris Mills** (`@chris-mills03`).

---

## Phase 2: Interactive Notebook, SemVer Artifacts, FSM Test Oracle, Mutation Testing & Pre-Commit Hooks (`v0.2.0`) — COMPLETED
- [x] Create primary interactive notebook [`CS440_Group2_Final_Project.ipynb`](../../../CS440_Group2_Final_Project.ipynb) (mirrored to `notebooks/01_quickstart_group2.ipynb`) with isolated `✍️ [HUMAN-AUTHORED REPORT SECTION — NO AI]` cells.
- [x] Add Semantic Versioning (`v0.2.0`) to all generated evaluation JSONs (`outputs/eval_v0.2.0_*.json`), figures (`reports/figures/v0.2.0_*.png`), and LaTeX tables (`reports/tables/v0.2.0_uise_benchmark_table.tex`).
- [x] Implement the Automated Visual QA Test Oracle Finite State Machine (`VisualQAOracleFSM` in `src/spot_the_glitch/evaluation/fsm.py`) and 7 FSM unit tests in `tests/test_fsm.py`.
- [x] Implement the Fault-Injection Mutation Testing Suite (`MutationTestingHarness` in `src/spot_the_glitch/evaluation/mutation_runner.py` & `tests/test_mutation.py`) achieving a **100.0% mutation score (9/9 mutants killed)**.
- [x] Add pre-commit linter and static code checker hooks (`.githooks/pre-commit`, `.pre-commit-config.yaml`, `scripts/lint_and_check.py`, `tests/test_linter_checker.py`).
- [x] Create [`CHANGELOG.md`](../../../CHANGELOG.md) following **Keep a Changelog** and update [`README.md`](../../../README.md).

---

## Phase 3: Real Dataset Acquisition & RQ1 CLIP Linear-Probe Scaling Experiments (GitHub Issues [#1](https://github.com/denizin42/spot-the-glitch/issues/1), [#2](https://github.com/denizin42/spot-the-glitch/issues/2))
- [ ] **[Issue #1]** Run `bash scripts/download_datasets.sh` and curate balanced gameplay evaluation splits in `data/raw/videogameqa`, `data/raw/glitchbench`, and `data/raw/refglitch`.
- [ ] **[Issue #1]** Verify `VideoGameQADataset`, `GlitchBenchDataset`, and `RefGlitchDataset` against curated splits and add dataset distribution checks.
- [ ] **[Issue #2]** Run CLIP Linear-Probe scaling experiments across `5%`, `10%`, `20%`, and `50%` training splits using real CLIP backbones (`vit_b32`, `vit_l14`).
- [ ] **[Issue #2]** Record Accuracy, F1, FPR, and FNR across split sizes and regenerate `v0.2.0_rq1_clip_probe_scaling.png`.

---

## Phase 4: RQ2 Multimodal VLM Benchmarks & Reference-Based Prompting (GitHub Issues [#3](https://github.com/denizin42/spot-the-glitch/issues/3), [#4](https://github.com/denizin42/spot-the-glitch/issues/4))
- [ ] **[Issue #3]** Benchmark **Gemini 2.5 Flash** (`GeminiVLMDetector`) and **GPT-4o** (`OpenAIVLMDetector`) under `zero-shot` and `few-shot` prompting paradigms.
- [ ] **[Issue #3]** Track token consumption and compute `$ USD per 1,000 images` via `CostTracker` to plot the Cost vs. Accuracy Pareto frontier (`v0.2.0_rq2_cost_accuracy_pareto.png`).
- [ ] **[Issue #4]** Evaluate `reference-based` (RefGlitch paired clean-vs-glitch) prompting on `RefGlitchDataset` and quantify False Positive Rate reduction toward $\text{FPR} < 5\%$.

---

## Phase 5: RQ3 4-Category Failure Taxonomy & FSM Oracle Calibration (GitHub Issues [#5](https://github.com/denizin42/spot-the-glitch/issues/5), [#6](https://github.com/denizin42/spot-the-glitch/issues/6))
- [ ] **[Issue #5]** Run `ErrorAnalyzer` across all CLIP and VLM predictions to compare per-category detection recall across **Clipping**, **Animation/Pose**, **Texture**, and **UI/HUD**.
- [ ] **[Issue #5]** Select representative False Negative (missed subtle clipping) and False Positive (stylized shader false alarm) case studies for the paper.
- [ ] **[Issue #6]** Calibrate `VisualQAOracleFSM` thresholds (`clip_clean_threshold` and `min_alert_confidence`) using real benchmark confidence scores and verify 100% mutation test score (`make mutation-test`).

---

## Phase 6: Final `v1.0.0` Artifact Export & 100% Human-Authored UISE 2027 Report (GitHub Issues [#7](https://github.com/denizin42/spot-the-glitch/issues/7), [#8](https://github.com/denizin42/spot-the-glitch/issues/8))
- [ ] **[Issue #7]** Bump project SemVer to `1.0.0`, re-execute `CS440_Group2_Final_Project.ipynb` end-to-end on the full benchmark dataset, and export `v1.0.0_*` figures and LaTeX tables.
- [ ] **[Issue #8 — NO AI]** Write human-authored analysis for **RQ1 (CLIP Baseline Observations)** in `CS440_Group2_Final_Project.ipynb`.
- [ ] **[Issue #8 — NO AI]** Write human-authored analysis for **RQ2 (Economic & Practical Viability / 5% FPR Alert Fatigue)** in `CS440_Group2_Final_Project.ipynb`.
- [ ] **[Issue #8 — NO AI]** Write human-authored analysis for **RQ3 (4-Category Failure Taxonomy Discussion)** in `CS440_Group2_Final_Project.ipynb`.
- [ ] **[Issue #8 — NO AI]** Write human-authored **Executive Summary, Threats to Validity, and Conclusion** and compile the final CS 440 / UISE 2027 report.
