# Implementation Plan: `uise2027_benchmark_and_report_20261025`

> **Legend:** `[x]` Completed | `[~]` In Progress | `[ ]` To Do

---

## Phase 1: Repository Scaffolding, Schemas & Collaborator Onboarding (`v0.1.0`) — COMPLETED
- [x] Scaffold `spot-the-glitch` Python package (`datasets`, `models`, `evaluation`, `analysis`, `utils`).
- [x] Implement synthetic fixtures (`data/sample_data/`), dataclasses (`GlitchSample`, `PredictionResult`), and VLM provider SDK wrappers (`GeminiVLMDetector`, `OpenAIVLMDetector`, `ClaudeVLMDetector`, `MockVLMDetector`).
- [x] Configure `denizin42/spot-the-glitch` GitHub repository and invite Group 2 teammates **James Richardson** (`@RichardsonJC`) and **Chris Mills** (`@chris-mills03`).

---

## Phase 2: Hands-On Lab Scaffolding, Notebook Workspace, Test Suite & Pre-Commit Hooks (`v0.2.0`) — COMPLETED
- [x] Convert core algorithmic modules (`datasets/base.py`, `models/clip_baseline.py`, `evaluation/metrics.py`, `evaluation/cost_tracker.py`, `models/prompts.py`, `analysis/error_analyzer.py`, `evaluation/fsm.py`) into documented `TODO` stubs for Group 2 hands-on implementation.
- [x] Structure primary interactive notebook [`CS440_Group2_Final_Project.ipynb`](../../../CS440_Group2_Final_Project.ipynb) with guided `# TODO (Issue #1–#6)` experimental cells and isolated `✍️ [HUMAN-AUTHORED REPORT SECTION — NO AI]` report sections.
- [x] Configure autograder-style test suite (`tests/conftest.py`, 37 unit/FSM tests, and 9 fault-injection mutants in `MutationTestingHarness`) that turns `XFAIL (TODO)` into `PASSED` as teammates complete each module.
- [x] Add pre-commit linter and static code checker hooks (`.githooks/pre-commit`, `.pre-commit-config.yaml`, `scripts/lint_and_check.py`).

---

## Phase 3: Dataset Implementation & RQ1 CLIP Linear-Probe Baseline (GitHub Issues [#1](https://github.com/denizin42/spot-the-glitch/issues/1), [#2](https://github.com/denizin42/spot-the-glitch/issues/2))
- [~] **[Issue #1]** Implement `filter_by_glitch_type()`, `get_distribution()`, and `stratified_split()` in `src/spot_the_glitch/datasets/base.py`, plus `_load()` in `videogameqa.py` and `refglitch.py`.
- [~] **[Issue #1]** Curate gameplay evaluation splits in `data/raw/` and complete **Step 2** of `CS440_Group2_Final_Project.ipynb` (verify `pytest tests/test_datasets.py --strict-todo` passes).
- [ ] **[Issue #2]** Implement `CLIPFeatureExtractor.extract_features()`, `CLIPLinearProbeDetector.fit()`, and `predict()` in `src/spot_the_glitch/models/clip_baseline.py`.
- [ ] **[Issue #2]** Complete **Step 3 (RQ1)** in `CS440_Group2_Final_Project.ipynb`: run CLIP Linear-Probe scaling across `5%`, `10%`, `20%`, and `50%` splits on held-out test samples (verify `pytest tests/test_clip_baseline.py --strict-todo` passes).

---

## Phase 4: RQ2 Metrics, Token Cost Economics & Multimodal VLM Prompting (GitHub Issues [#3](https://github.com/denizin42/spot-the-glitch/issues/3), [#4](https://github.com/denizin42/spot-the-glitch/issues/4))
- [ ] **[Issue #3]** Implement `compute_counts()` and `calculate_metrics()` in `src/spot_the_glitch/evaluation/metrics.py`, and `calculate_cost()` / `get_summary()` in `src/spot_the_glitch/evaluation/cost_tracker.py`.
- [ ] **[Issue #3]** Implement `build_prompt()` and `parse_vlm_json_response()` in `src/spot_the_glitch/models/prompts.py`, and benchmark Zero-Shot & Few-Shot CoT VLMs in **Step 4 & Step 5** of `CS440_Group2_Final_Project.ipynb` (verify `test_metrics.py`, `test_prompts.py`, and `test_vlm_providers.py` pass).
- [ ] **[Issue #4]** Refine `REFERENCE_BASED_SYSTEM_PROMPT` in `prompts.py`, evaluate clean-vs-glitch paired prompting on `RefGlitchDataset` in **Step 4B** of `CS440_Group2_Final_Project.ipynb`, and quantify False Positive Rate reduction toward $\text{FPR} < 5\%$.

---

## Phase 5: RQ3 4-Category Failure Taxonomy & Two-Tier FSM Test Oracle (GitHub Issues [#5](https://github.com/denizin42/spot-the-glitch/issues/5), [#6](https://github.com/denizin42/spot-the-glitch/issues/6))
- [ ] **[Issue #5]** Implement `ErrorAnalyzer.analyze()` in `src/spot_the_glitch/analysis/error_analyzer.py` to compute per-category detection recall across **Clipping**, **Animation/Pose**, **Texture**, and **UI/HUD** and collect FP/FN samples.
- [ ] **[Issue #5]** Complete **Step 6 (RQ3)** in `CS440_Group2_Final_Project.ipynb` and select representative False Negative and False Positive gameplay case studies for the report.
- [ ] **[Issue #6]** Implement `VisualQAOracleFSM.trigger()` and `process_sample()` in `src/spot_the_glitch/evaluation/fsm.py` and complete **Step 7** in `CS440_Group2_Final_Project.ipynb`.
- [ ] **[Issue #6]** Verify all 37 unit tests pass strictly (`PYTHONPATH=src pytest tests/ --strict-todo`) and all **9/9 fault-injection mutants are killed (`100.0%` mutation score via `make mutation-test`)**.

---

## Phase 6: Final `v1.0.0` Artifact Export & 100% Human-Authored UISE 2027 Report (GitHub Issues [#7](https://github.com/denizin42/spot-the-glitch/issues/7), [#8](https://github.com/denizin42/spot-the-glitch/issues/8))
- [ ] **[Issue #7]** Bump project SemVer to `1.0.0`, execute all completed cells of `CS440_Group2_Final_Project.ipynb` end-to-end, and export `v1.0.0_*` figures and UISE 2027 LaTeX tables.
- [ ] **[Issue #8 — NO AI]** Write human-authored analysis for **RQ1 (CLIP Baseline Observations)** in `CS440_Group2_Final_Project.ipynb`.
- [ ] **[Issue #8 — NO AI]** Write human-authored analysis for **RQ2 (Economic & Practical Viability / 5% FPR Alert Fatigue)** in `CS440_Group2_Final_Project.ipynb`.
- [ ] **[Issue #8 — NO AI]** Write human-authored analysis for **RQ3 (4-Category Failure Taxonomy Discussion)** in `CS440_Group2_Final_Project.ipynb`.
- [ ] **[Issue #8 — NO AI]** Write human-authored **Introduction, Methodology, Results, Failure Analysis, and Conclusion** in `CS440_Group2_Final_Project.ipynb` and compile the final submission.
