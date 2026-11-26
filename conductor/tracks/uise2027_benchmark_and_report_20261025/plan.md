# Implementation Plan: `uise2027_benchmark_and_report_20261025`

> **Legend:** `[x]` Completed | `[~]` In Progress | `[ ]` To Do

---

## Phase 1: Repository Scaffolding, Schemas & Collaborator Onboarding (`v0.1.0`) — COMPLETED

- [x] Scaffold `spot-the-glitch` Python package (`datasets`, `models`, `evaluation`, `analysis`, `utils`).
- [x] Implement synthetic fixtures (`data/sample_data/`), dataclasses (`GlitchSample`, `PredictionResult`), and VLM provider SDK wrappers (`GeminiVLMDetector`, `OpenAIVLMDetector`, `ClaudeVLMDetector`, `MockVLMDetector`).
- [x] Configure `denizin42/spot-the-glitch` GitHub repository and invite Group 2 teammates **James Richardson** (`@RichardsonJC`) and **Chris Mills** (`@chris-mills03`).

---

## Phase 2: Hands-On Lab Scaffolding, Notebook Workspace, Test Suite & Pre-Commit Hooks (`v0.2.0`) — COMPLETED

- [x] Structure primary interactive notebook [`CS440_Group2_Final_Project.ipynb`](../../../CS440_Group2_Final_Project.ipynb) with experimental cells and isolated `✍️ [HUMAN-AUTHORED REPORT SECTION — NO AI]` report sections.
- [x] Configure autograder-style test suite (`tests/conftest.py`, unit/FSM tests, and 9 fault-injection mutants in `MutationTestingHarness`).
- [x] Add pre-commit linter and static code checker hooks (`.githooks/pre-commit`, `.pre-commit-config.yaml`, `scripts/lint_and_check.py`).

---

## Phase 3: Dataset Implementation & RQ1 CLIP Linear-Probe Baseline (Issues [#1](https://github.com/denizin42/spot-the-glitch/issues/1), [#2](https://github.com/denizin42/spot-the-glitch/issues/2)) — COMPLETED

- [x] **[Issue #1]** Implemented `filter_by_glitch_type()`, `get_distribution()`, `stratified_split()`, `VideoGameQABenchDataset`, `RefGlitchDataset`, and `scripts/filter_datasets.py` (PR #20).
- [x] **[Issue #2]** Implemented `CLIPFeatureExtractor` and `CLIPLinearProbeDetector` (`solver="liblinear"`, `float64`) plus Notebook Step 3 scaling across `5%`, `10%`, `20%`, and `50%` splits (PR #19, PR #25).

---

## Phase 4: RQ2 Metrics, Token Cost Economics & Multimodal VLM Prompting (Issues [#3](https://github.com/denizin42/spot-the-glitch/issues/3), [#4](https://github.com/denizin42/spot-the-glitch/issues/4)) — COMPLETED

- [x] **[Issue #3]** Implemented `compute_counts()`, `calculate_metrics()`, `CostTracker`, `build_prompt()`, and `parse_vlm_json_response()` (PR #21).
- [x] **[Issue #4]** Extracted shared `BaseVLMDetector`, hardened live Gemini evaluation (REST transport, 640px JPEG compression, concurrency, JSONL checkpoints), and completed Notebook Step 4B & Step 5 (PR #24, PR #25, PR #27).

---

## Phase 5: RQ3 4-Category Failure Taxonomy & Two-Tier FSM Test Oracle (Issues [#5](https://github.com/denizin42/spot-the-glitch/issues/5), [#6](https://github.com/denizin42/spot-the-glitch/issues/6)) — COMPLETED

- [x] **[Issue #5]** Implemented `ErrorAnalyzer.analyze()` (`tests/test_error_analyzer.py`) and GlitchBench 4-category `labels.json` export for RQ3 recall across Clipping, Animation/Pose, Texture, and UI (PR #23, PR #27).
- [x] **[Issue #6]** Implemented `VisualQAOracleFSM.trigger()` and `process_sample()` with Notebook Step 7 `ReplayDetector` and verified **9/9 mutants killed (100.0% mutation score)** (PR #22).

---

## Phase 6: Final `v1.0.0` Artifact Export & Handoff to Tracks 2 & 3 (Issues [#7](https://github.com/denizin42/spot-the-glitch/issues/7), [#8](https://github.com/denizin42/spot-the-glitch/issues/8))

- [x] **[Issue #7]** Bumped SemVer to `1.0.0` and wired Notebook Step 7B `v1.0.0_*` figure and LaTeX table exports (PR #26).
- [ ] **[Handoff → Track 2]** Final DataFrame notebook execution, GlitchBench RQ3 live run, PR #27 merge, and `v1.0.0` git tag — tracked in [`live_experiments_and_v1_release_20261126`](../live_experiments_and_v1_release_20261126/plan.md).
- [ ] **[Handoff → Track 3 / Issue #8 — NO AI]** 100% human-authored 4+ page IEEEtran PDF report, walkthrough video, `group_2.zip`, and peer evaluation — tracked in [`final_submission_and_report_20261126`](../final_submission_and_report_20261126/plan.md).
