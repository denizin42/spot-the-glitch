# Changelog

All notable changes to **"Spot the Glitch"** (`spot-the-glitch`) will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Added
- **Static-Image Dataset Filter (`scripts/filter_datasets.py`, `datasets/filtering.py`):** Filters VideoGameQA-Bench, GlitchBench, and RefGlitch to static images plus minimal labels in `data/processed/filtered_images/`, with a dry run by default and a kept/removed/storage/broken-reference report. GlitchBench output holds images and IDs only. Raw data is never modified.

### Changed
- **Dataset Downloads (`scripts/download_datasets.sh`):** Skips VideoGameQA-Bench videos (~31.5 GB) and accepts a `RAW_DIR` override.
- **Hands-On Lab Scaffolding (`TODO (Issue #1–#6)`):** Converted the 5 core algorithmic modules (`datasets/base.py`, `datasets/videogameqa.py`, `datasets/refglitch.py`, `models/clip_baseline.py`, `evaluation/metrics.py`, `evaluation/cost_tracker.py`, `models/prompts.py`, `analysis/error_analyzer.py`, and `evaluation/fsm.py`) and experimental code cells in `CS440_Group2_Final_Project.ipynb` into documented `TODO` exercises so Group 2 teammates implement the core AI/ML/QA logic first-hand.
- **Autograder Pytest Harness (`tests/conftest.py`):** Added `pytest` hook that marks unimplemented `NotImplementedError("TODO ...")` stubs as `XFAIL` by default (allowing parallel team commits) and supports `--strict-todo` to enforce strict pass/fail checks per module.
- **GitHub Issue Sync Script (`scripts/sync_github_issues.sh`):** Added automated `gh issue edit` script aligning GitHub Issues `#1`–`#8` with the hands-on `TODO` file targets and notebook steps.

### Planned
- Full-scale evaluation runs on VideoGameQA-Bench, GlitchBench, and RefGlitch-Bench splits.
- Human-authored experimental findings and analysis sections in `CS440_Group2_Final_Project.ipynb` for UISE 2027 submission.

---

## [0.2.0] - 2026-10-25

### Added
- **Interactive Jupyter Notebook Workflow (`CS440_Group2_Final_Project.ipynb`):** End-to-end executable notebook covering dataset gallery visualization, RQ1 CLIP linear-probe scaling (`5%`, `10%`, `20%`, `50%` splits), RQ2 Zero-Shot / Few-Shot / Reference-Based VLM evaluation, Cost vs. Accuracy Pareto frontier plots, and RQ3 4-category Failure Taxonomy recall charts.
- **Academic Integrity Guard (`✍️ [HUMAN-AUTHORED REPORT SECTION — NO AI]`):** Isolated human-only report placeholders in the notebook and added an automated static check (`check_notebook_academic_integrity`) enforcing CS 440's policy prohibiting AI-written report prose.
- **Semantic Versioning on Generated Artifacts (`v0.2.0`):** Added `format_semver_tag()`, `save_versioned_figure()`, and `save_versioned_latex_table()` so all evaluation JSON outputs (`outputs/eval_v0.2.0_<model>_<paradigm>.json`), figures (`reports/figures/v0.2.0_<name>.png`), and LaTeX tables (`reports/tables/v0.2.0_uise_benchmark_table.tex`) carry explicit SemVer tags and metadata (`"artifact_version": "v0.2.0"`).
- **Automated Visual QA Test Oracle Finite State Machine (`src/spot_the_glitch/evaluation/fsm.py`):** Implemented deterministic `VisualQAOracleFSM` (`OracleState` & `OracleEvent`) modeling two-stage QA triage (`IDLE` -> `INGESTING_FRAME` -> `RUNNING_CLIP_PROBE` -> `ESCALATING_TO_VLM` -> `CLASSIFYING_TAXONOMY` -> `FLAGGED_GLITCH` / `SUPPRESSED_ALERT` / `VERIFIED_CLEAN` / `QUARANTINED_ERROR`) with 5% FPR alert-fatigue suppression and full unit test coverage in `tests/test_fsm.py`.
- **Fault-Injection Mutation Testing Suite (`src/spot_the_glitch/evaluation/mutation_runner.py`):** Added `MutationTestingHarness` (`scripts/run_mutation_tests.py` and `tests/test_mutation.py`) injecting 9 targeted mutants across confusion-matrix metrics, FSM transition guards, taxonomy alias resolution, and VLM cost tracking, verifying a **100.0% mutation score (9/9 mutants killed)**.
- **Pre-Commit Linter & Static Code Checker Hooks (`.githooks/pre-commit`, `.pre-commit-config.yaml`, `scripts/lint_and_check.py`):** Automated pre-commit verification enforcing SemVer alignment across `pyproject.toml`, `configs/default.yaml`, and `spot_the_glitch.__version__`, Python AST syntax & API key hygiene, notebook academic integrity guards, `ruff` linting, and the `pytest` suite.
- **Visualization Module (`src/spot_the_glitch/analysis/visualizer.py`):** Added `plot_dataset_gallery`, `plot_clip_probe_scaling`, `plot_model_comparison`, `plot_cost_vs_accuracy_pareto`, `plot_taxonomy_recall`, and `build_comparison_dataframe` with unit tests in `tests/test_visualizer.py`.
- **Group 2 Team Roster & Collaborator Permissions:** Added teammates **James Richardson** (`@RichardsonJC`) and **Chris Mills** (`@chris-mills03`) alongside **David Jablonski** (`@denizin42`) across `pyproject.toml`, `README.md`, `CONTRIBUTING.md`, `LICENSE`, and `.github/CODEOWNERS`.
- **Conductor Track & GitHub Issues Roadmap (`conductor/`):** Added Conductor workflow management (`conductor/index.md`, `conductor/CONDUCTOR_SUMMARY.md`, `conductor/tracks.md`, and active track `uise2027_benchmark_and_report_20261025`) linked directly to GitHub Issues `#1`–`#8`.
- **Multi-Agent AI Coding Support (Claude Code, OpenAI Codex/Copilot, & Gemini):** Added vendor-neutral repository instructions (`CLAUDE.md`, `AGENTS.md`, `GEMINI.md`), Claude Code settings and custom slash commands (`.claude/settings.json`, `.claude/commands/{verify,benchmark,zenhub-task}.md`), OpenAI Codex CLI config (`.codex/config.yaml`), GitHub Copilot instructions (`.github/copilot-instructions.md`), and `ClaudeVLMDetector` (`src/spot_the_glitch/models/vlm_claude.py`) with unit tests (`tests/test_vlm_providers.py`).
- **ZenHub Project Management Integration:** Added `.github/ISSUE_TEMPLATE/zenhub_task.md`, updated `.github/PULL_REQUEST_TEMPLATE.md` with ZenHub pipeline transition keywords (`Connects to #`, `Closes #`), added `docs/AI_AND_ZENHUB_GUIDE.md`, and enforced multi-agent/ZenHub config parity in `check_multi_agent_and_zenhub_hygiene()`.

### Changed
- Renamed workspace directory from `Project2` to `final_project/spot-the-glitch` and configured GitHub repository [`denizin42/spot-the-glitch`](https://github.com/denizin42/spot-the-glitch).
- Updated `MockVLMDetector` to use `zlib.crc32` instead of salted Python `hash()` for deterministic cross-process reproducibility.
- Expanded `Makefile` with `make hooks`, `make fsm-test`, `make mutation-test`, and `make lint` targets, and updated `.github/workflows/ci.yml` to run static checks and mutation tests on every push and pull request.

### Fixed
- Wrapped `dotenv` import in `CS440_Group2_Final_Project.ipynb` with a safe fallback when `python-dotenv` is not installed in the active Jupyter kernel.
- Unified markdown-fenced JSON extraction across `GeminiVLMDetector`, `OpenAIVLMDetector`, and `ClaudeVLMDetector` via `parse_vlm_json_response()`, eliminated duplicate reference image disk reads, standardized top-level optional SDK imports and `api_key` resolution, added explicit UTF-8 encoding in `BenchmarkEvaluator.evaluate`, and expanded secret scanning in `code_checker.py` to detect HuggingFace (`hf_`) tokens.

---

## [0.1.0] - 2026-10-25

### Added
- Initial project scaffolding for CS 440 Group 2 (*"Spot the Glitch: Can Vision-Language Models Replace Manual Visual QA in Games?"*, targeting ICSE 2027 UISE Workshop).
- Dataset loaders (`VideoGameQADataset`, `GlitchBenchDataset`, `RefGlitchDataset`, and synthetic `SampleGlitchDataset` with 7 built-in test fixtures across `clean`, `clipping`, `animation_pose`, `texture`, and `ui`).
- Lightweight `CLIPLinearProbeDetector` baseline supporting configurable training splits (`5%`, `10%`, `20%`) and `GeminiVLMDetector` / `OpenAIVLMDetector` / `MockVLMDetector` model wrappers.
- Core evaluation metrics (`calculate_metrics` computing Accuracy, FPR, FNR, Precision, Recall, Specificity, F1), `CostTracker` ($/image token accounting), and `ErrorAnalyzer` 4-category failure taxonomy breakdown.

[Unreleased]: https://github.com/denizin42/spot-the-glitch/compare/v0.2.0...HEAD
[0.2.0]: https://github.com/denizin42/spot-the-glitch/compare/v0.1.0...v0.2.0
[0.1.0]: https://github.com/denizin42/spot-the-glitch/releases/tag/v0.1.0
