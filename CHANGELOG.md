# Changelog

All notable changes to **"Spot the Glitch"** (`spot-the-glitch`) will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

- **Dual Frozen-Backbone Reporting (`CLIP ViT-B/32` + `SigLIP-base-p16`), Tracked Report Figures/Tables & Claude Results Docs (`analysis/visualizer.py`, `CS440_Group2_Final_Project.ipynb`, `.gitignore`, `docs/RESULTS_AND_INTERPRETATION.md`, `tests/test_visualizer.py`):** Fixed `_short_model_label()` to preserve distinct `CLIP ViT-B/32`, `SigLIP-base-p16`, and `CLIP+SigLIP (1280d)` labels; upgraded `plot_clip_probe_scaling()` to render side-by-side panels when multiple frozen backbones are evaluated; added standalone `SigLIP-base-p16` (`5%`–`50%`) alongside `CLIP ViT-B/32` in Notebook Steps 3, 4B, 6, and 7B LaTeX table; expanded Step 6B to all 10 controlled tuning stages (including calibrated SigLIP); un-ignored `!reports/figures/v*.png` and `!reports/tables/v*.tex` in `.gitignore` so teammates can compile `reports/paper/main.tex` directly; documented verified `claude-sonnet-5-5` VideoGameQA & GlitchBench RQ3 results in `docs/RESULTS_AND_INTERPRETATION.md`; and added 2 TDD visualizer tests (**134 passing tests**).
- **Zero-Key Cached VLM Replay & Shared Checkpoint/Eval Tracking (`models/vlm_replay.py`, `evaluation/evaluator.py`, `.gitignore`, `CS440_Group2_Final_Project.ipynb`, `tests/test_vlm_replay.py`):** Added `SavedEvalReplayDetector` so every provider (Gemini, OpenAI, Claude) automatically replays saved `outputs/eval_v*.json` or `.ckpt_v*.jsonl` artifacts when `USE_LIVE_* = False` or its API key is unset (while running live when `USE_LIVE_* = True` and key is configured), updated `CLAUDE_MODEL = "claude-sonnet-5-5"`, and un-ignored `!outputs/.ckpt_v*.jsonl` and `!outputs/eval_v*.json` (excluding `mock-vlm`) in `.gitignore` (**132 passing tests**).
- **Fresh-Install Packaging & ICSE 2027 Template Hardening (`requirements.txt`, `pyproject.toml`, `scripts/setup.sh`, `reports/paper/main.tex`, `tests/test_packaging.py`):** Added explicit `huggingface_hub`, `sentencepiece`, `protobuf`, and `jupyterlab` dependencies for clean-machine dataset downloads, SigLIP tokenization, and JupyterLab execution; removed broken `spot_the_glitch.scripts.*` console entrypoints from `pyproject.toml`; included `tracking` (`mlflow`) in `scripts/setup.sh`; updated `reports/paper/main.tex` to `\documentclass[10pt,conference]{IEEEtran}` per ICSE 2027 formatting guidelines; and added 4 TDD packaging tests (**127 passing tests**).
- **Comprehensive `v1.3.0` Documentation Sync (`README.md`, `TEAM_ONBOARDING.md`, `CONTRIBUTING.md`, `docs/*.md`, `conductor/*.md`):** Synchronized all badges, test counts (`123` passing tests), MLflow metrics (`38` runs + `13` GenAI traces), 8 `v1.3.0` publication figures, `reports/paper/main.tex` IEEEtran scaffold, `(image_path, sample_id)` checkpoint keying, `parse_failed` visibility, strict `< 5%` FPR / `0.30–0.90` max-F1 calibration glossary, and `make smoke-test` across all top-level, `docs/`, and `conductor/` guides.
- **True-Best Matrix Selection (`analysis/visualizer.py`, `tests/test_visualizer.py`):** Extended `plot_all_vs_all_matrix()` `★` best-cell selection to include standalone VLM (top row) and standalone local probe (left column) baselines alongside interior Two-Tier FSM combinations, with unit test coverage.
- **Executed `v1.3.0` Notebook Outputs & Blank IEEEtran Paper Scaffold (`CS440_Group2_Final_Project.ipynb`, `reports/paper/main.tex`, `.gitignore`):** Committed executed `v1.3.0` notebook outputs, added prose-free `IEEEtran` LaTeX template (`reports/paper/main.tex`) wired to `reports/tables/v1.3.0_uise_benchmark_table.tex` and `reports/figures/v1.3.0_*.png`, and added LaTeX build temp-file ignores to `.gitignore`.
- **5 High-Confidence Bug Fixes (`models/base.py`, `models/clip_baseline.py`, `evaluation/evaluator.py`, `CS440_Group2_Final_Project.ipynb`, `notebooks/01_quickstart_group2.ipynb`, `tests/`):**
  - Anchored `!bash {REPO_ROOT}/scripts/download_datasets.sh` so notebooks run cleanly from `notebooks/` as well as repo root.
  - Added `_has_api_key()` guard in Notebook Step 4B so missing/placeholder `.env` keys automatically fall back to `MockVLMDetector` without interrupting offline runs.
  - Surfaced `metadata["parse_failed"] = True` in `build_vlm_prediction_result()` and `parse_failure_count` in `BenchmarkEvaluator` so malformed/empty VLM responses are never silently hidden.
  - Keyed resume checkpoints by `(dataset_name, sample_id)` (with backwards-compatible fallback for legacy checkpoints) to prevent cross-dataset ID collisions.
  - Enabled full threshold sweep (`0.30–0.90`) in `fit_calibrated(..., target_fpr=None)` so unconstrained max-F1 calibration tunes both `C` and `decision_threshold` (**123 passing tests**).
- **Code Refactor Deduplication (`evaluation/mlflow_tracing.py`, `models/vlm_gemini.py`, `models/vlm_openai.py`, `models/clip_baseline.py`, `analysis/visualizer.py`):** Extracted `record_vlm_span_outputs()`, `CLIPLinearProbeDetector._fit_classifier()`, and `_plot_acc_f1_fpr_bars()` to eliminate `jscpd` token clones across VLM tracing, CLIP calibration, and Matplotlib bar charts with zero coverage regression (**122 passing tests**).
- **Step 7A Statistical Rigor & Makefile Parity (`CS440_Group2_Final_Project.ipynb`, `Makefile`):** Froze `vlm_eval_samples` (unique IDs, both classes, 100% coverage asserted) before the Stage 1 × Stage 2 FSM matrix loop, validated unique Stage 2 run IDs, switched ranking to full-precision unrounded `(_passes_fpr, _f1_raw, _acc_raw)`, prevented silent `$0.00` cost fallbacks on missing spend, labeled the selected best FSM honestly as `Best Observed on Held-Out Split`, enforced `assert 9/9` on the mutation gate, added empty/fallback guards, and added the `make smoke-test` alias (`smoke-test: mock-run`) to `Makefile`.
- **External Review Audit Fixes (`README.md`, `docs/RESULTS_AND_INTERPRETATION.md`, `TEAM_ONBOARDING.md`, `models/clip_baseline.py`, `tests/test_metrics.py`, `tests/test_evaluator.py`):**
  - Unified all `README.md` test counts to **`122 passing tests (92% coverage)`** and synced all version examples to **`v1.3.0`** (explicitly distinguishing historical `v1.0.0–v1.2.0` artifacts).
  - Documented the exact `VideoGameQA-Bench` split (`1,686` total → `843` `train_pool` / `843` held-out `eval_samples` → `150` stratified `71` clean / `79` glitched aligned across all models), GlitchBench RQ3 binary detection-recall definition (FPR `N/A` on all-positive frames), and strict `< 5%` alert-fatigue criterion (`fpr_val < target_fpr` in `fit_calibrated()`).
  - Added TDD tests verifying asymmetric Precision/Recall (`TP=6, FP=2, TN=18, FN=4`), strict `1/20 = 0.05` boundary failure, and identical full-run cost accounting on checkpoint resume vs. uninterrupted runs (**122 passing tests**).
- **Code Review Hardening (`CS440_Group2_Final_Project.ipynb`, `analysis/visualizer.py`, `tests/test_visualizer.py`):** Replaced `repr(h)` escalation check with typed `h.target_state == OracleState.ESCALATING_TO_VLM` in Step 7A, tightened `plot_fsm_triage_and_matrix()` right-panel accuracy axis to `0–105%` with clean in-bar white labels, moved `matplotlib.pyplot` to top-level imports in `test_visualizer.py`, and added assertions for tuning `ΔAcc`/`ΔFPR` labels, `<=105%` axis bounds, and All-vs-All `★` best-cell selection.
- **Visual Notebook Overhaul — Baseline → 3-Step Tuning → Visual FSM Diagram (`analysis/visualizer.py`, `tests/test_visualizer.py`, `CS440_Group2_Final_Project.ipynb`):** Added `plot_tuning_progression()` and `plot_fsm_triage_and_matrix()` (2-panel FSM triage funnel + ranked Top-8 Stage 1 × Stage 2 combinations chart) with unit tests; restructured the notebook so Steps 3–6 present pure uncalibrated baselines, Step 6B presents the controlled 3-step tuning progression chart, and Step 7A leads with the #1 Best Two-Tier FSM run, visual diagram, compact Top-6 table, and 1-line `9/9 (100%)` mutation badge (**120 passing tests**).
- **Publication Figure Polish for 10-Series `v1.3.0` Plots (`analysis/visualizer.py`):** Rotated x-axis labels (`22°`) and dynamically widened `plot_model_comparison()` for `>6` series, moved the `plot_cost_vs_accuracy_pareto()` legend outside above the plot area, and added bottom-to-top greedy vertical collision resolution so 10-series `v1.3.0` PNGs have zero overlapping labels or crossed leader lines.
- *(Planned)* Final human-authored CS 440 IEEEtran report (Issue #8), walkthrough video (Issue #31), and Track 3 `group_2.zip` Canvas packaging (Issue #32).

---

## [1.3.0] - 2026-11-26

### Added

- **Full Two-Tier FSM Combination Matrix (`CS440_Group2_Final_Project.ipynb`, `docs/RESULTS_AND_INTERPRETATION.md`):** Expanded Step 7A to evaluate all Stage 1 local probes (`CLIP-20%`, `CLIP-50%`, `CLIP cal-*`, `CLIP+SigLIP cal-*`) × all Stage 2 VLM runs (`gemini-3.8-flash` & `gpt-6-luna`) via `ReplayDetector` (`$0.00`), surfacing the top operating point (`CLIP+SigLIP cal-fpr5` → `gemini-3.8-flash few-shot`: **`91.3% Acc`, `0.0% FPR`, `0.910 F1`, `$0.722/1k`**).
- **Clean Notebook Logging & Section 7 Context (`models/clip_baseline.py`, `CS440_Group2_Final_Project.ipynb`):** Scoped `transformers` logging to `ERROR` while loading `AutoProcessor`/`AutoModel` (silencing harmless upstream SigLIP `bos_token_id`/`eos_token_id` warnings), updated Step 7 header to `v1.2.0`, and added concise Markdown explainers before Steps 7A, 7B, 7C, and 7D.
- **Tuning Step 3 — Conservative Low-FPR VLM Prompt Mode & Calibration Glossary (`models/prompts.py`, `tests/test_prompts.py`, `CS440_Group2_Final_Project.ipynb`, `docs/RESULTS_AND_INTERPRETATION.md`, `docs/MODELS_AND_EVALUATION.md`):** Added `CONSERVATIVE_SYSTEM_PROMPT` (`paradigm="conservative"`) with unit test and Notebook Cell 9 update; evaluated live on `gpt-6-luna` (`FPR 42.2% -> 22.5%`, `58.0% Acc`, `$0.276/1k`) and `gemini-3.8-flash` (`FPR 43.7% -> 36.6%`, `71.3% Acc`, `$1.368/1k`), synced `+2` MLflow runs (`38` total), added calibration tag glossary (`calibrated-fpr5`, `calibrated-maxf1`, `C`, `thr`, `conservative`) to `docs/RESULTS_AND_INTERPRETATION.md`, and verified **119 passing tests**.
- **Tuning Step 2 — Multi-Backbone `CLIP + SigLIP` (1280-dim) Fusion & Two-Tier FSM (`models/clip_baseline.py`, `tests/test_clip_baseline.py`, `CS440_Group2_Final_Project.ipynb`, `docs/RESULTS_AND_INTERPRETATION.md`):** Added `backbone_names` multi-encoder concatenation to `CLIPLinearProbeDetector` and wired it into Notebook Cells 6 & 10, achieving **`91.3% Acc / 0.916 F1`** (`calibrated-maxf1`) and **`84.0% Acc / 2.8% FPR`** (`calibrated-fpr5`) locally (`$0.005/1k`), and **`82.7% Acc / 0.0% FPR` (`0.803 F1`, 60.7% VLM cost reduction)** in the Two-Tier FSM with `gemini-3.8-flash` (+4 MLflow runs → `36` total, **118 passing tests**).
- **Tuning Step 1 — Zero-Leakage Calibrated CLIP Probe (`models/clip_baseline.py`, `tests/test_clip_baseline.py`, `docs/RESULTS_AND_INTERPRETATION.md`):** Added `decision_threshold` and `fit_calibrated()` (5-fold CV `C` + `target_fpr=0.05` threshold selection strictly on `train_pool`), improving `CLIP ViT-B/32` on held-out VideoGameQA-Bench (`n=150`) from `73.3% Acc / 35.2% FPR` to **`84.7% Acc / 1.4% FPR` (`0.832 F1`)** (`calibrated-fpr5`) and **`90.0% Acc / 5.6% FPR` (`0.901 F1`)** (`calibrated-maxf1`) at `$0.005/1k` (+4 MLflow runs, **117 passing tests**).
- **Multi-Provider Notebook Evaluation (`CS440_Group2_Final_Project.ipynb`):** Upgraded Step 4B (Cell 10) and Step 6 (Cell 15) from an exclusive `if/elif` single-provider check to a `vlm_detectors` list so all enabled live providers (`gemini-3.8-flash` and `gpt-6-luna`) run and compare side by side in a single notebook pass with JSONL checkpoint reuse.
- **OpenAI `gpt-6-luna` & SigLIP (`google/siglip-base-patch16-224`) Cross-Provider Benchmark (`models/vlm_openai.py`, `models/clip_baseline.py`, `evaluation/cost_tracker.py`, `scripts/run_traced_oracle.py`, `tests/`, `docs/`, `README.md`, `TEAM_ONBOARDING.md`):**
  - Upgraded `OpenAIVLMDetector` to use `max_completion_tokens=1536` (supporting reasoning models like `gpt-6-luna`), 5-attempt exponential retry on transient `429`/5xx/timeouts, and opt-in MLflow GenAI `LLM` span tracing (`openai_vlm_predict`).
  - Added verified OpenAI pricing for `gpt-6-luna` (`$0.10/$0.50`), `gpt-5-mini` (`$0.25/$2.00`), and `gpt-4.1-mini` (`$0.40/$1.60`) in `CostTracker`.
  - Generalized `CLIPFeatureExtractor` to `AutoModel` / `AutoProcessor` with `_encode_hf_inputs()` so modern local vision encoders without `visual_projection` (e.g., `google/siglip-base-patch16-224`) work as drop-in baselines.
  - Executed aligned `702`-frame `gpt-6-luna` sweep (`$0.1811` total) + local `SigLIP-base-p16` ablation (`$0.00`), synced `+12` runs (`28` total) and `+3` OpenAI GenAI traces (`13` total) into `mlruns/mlflow.db`, added 3 TDD tests (**115 passing tests**), and updated `docs/RESULTS_AND_INTERPRETATION.md`, `docs/MODELS_AND_EVALUATION.md`, `TEAM_ONBOARDING.md`, and `README.md`.
- **Team Onboarding & Contribution Guide Sync (`TEAM_ONBOARDING.md`, `CONTRIBUTING.md`, `README.md`):** Updated `TEAM_ONBOARDING.md` and `CONTRIBUTING.md` from Phase 1 scaffolding to `v1.2.0` (`112` passing tests, `92%` coverage, Track 1 & 2 complete, Track 3 `#8`/`#31`/`#32` open), added zero-cost result inspection (`make mlflow-ui` + `docs/RESULTS_AND_INTERPRETATION.md`), updated repo layout, and synced team collaboration links in `README.md`.
- **Teammate Results & Documentation Sync (`docs/RESULTS_AND_INTERPRETATION.md`, `README.md`, `docs/README.md`, `docs/MODELS_AND_EVALUATION.md`):** Added a strictly factual, non-prose teammate reference guide covering zero-cost result inspection (`make mlflow-ui`), offline vs. live reproduction, metric formulas, verified `v1.2.0` / `v1.1.0` benchmark tables, and figure-to-RQ mapping; updated stale test counts (`112` tests, `92%` coverage) and `v1.2.0` references across top-level docs.
- **Code Refactor Deduplication & Coverage Boost (`models/clip_baseline.py`, `models/base.py`, `models/vlm_claude.py`, `models/vlm_openai.py`, `tests/`):** Extracted `_load_cached_embedding()` / `_save_cached_embedding()` and `BaseVLMDetector._prepare_base64_inputs()` (cutting token duplication from `0.73%` to `0.15%`), and added CI-safe stub tests for `OpenAIVLMDetector`, `ClaudeVLMDetector`, `FailureReport` formatting, and `image_utils.py` (**112 passing tests**, **92%+ coverage**).
- **Sample Dataset Path Resolution Fix (`datasets/synthetic_fixtures.py`, `tests/test_datasets.py`):** Stored portable filenames in `generate_sample_fixtures()` and fixed `SampleGlitchDataset._resolve_path()` so prefixed relative paths in `metadata.json` never double-prefix (`data/sample_data/data/sample_data/...`) when pytest runs from a parent VS Code workspace folder.
- **MLflow GenAI Tracing Instrumentation (`evaluation/mlflow_tracing.py`, `fsm.py`, `clip_baseline.py`, `vlm_gemini.py`, `scripts/run_traced_oracle.py`, `Makefile`):** Added CI-safe, opt-in MLflow 3.x GenAI span tracing (`visual_qa_oracle_fsm` `CHAIN` -> `clip_linear_probe` `TOOL` + `gemini_vlm_predict` `LLM` with `mlflow.chat.tokenUsage`, model/provider attributes, and readable trace previews) consolidated under `sqlite:///mlruns/mlflow.db` Experiment `1` (`spot-the-glitch`), with persisted trace readback verification (`make mlflow-trace`) and 4 new TDD tests.
- **Conductor & Track 3 Prerequisite Sync (`README.md`, `requirements.txt`, `conductor/`):** Added explicit GitHub repository link in `README.md` header, added `mlflow>=2.14.0` & `ipykernel>=6.20.0` to `requirements.txt`, and synchronized all Conductor hub/track files with `v1.2.0` (`101` tests, closed `#1`–`#7`/`#29`–`#30`, active Track 3 `#8`/`#31`/`#32`).
- *(Planned)* Final human-authored CS 440 IEEEtran report (Issue #8) and optional RefGlitch paired evaluation once HuggingFace gated access is approved.

---

## [1.2.0] - 2026-11-26

### Added

- **Gemini 3.x & Gemini 4 Cost Accounting (`evaluation/cost_tracker.py`, `tests/test_evaluator.py`):** Added verified token pricing for `gemini-3.8-flash` (`$0.75/$3.75`), `gemini-3.5-flash-lite` (`$0.30/$2.50`), `gemini-3.1-flash-lite` (`$0.25/$1.50`), `gemini-4-hydrogen` (`$1.50/$7.50`), `gemini-4-neon` (`$3.00/$15.00`), and `gemini-4-carbon` (`$2.00/$10.00`) with 1-to-1 unit tests.
- **Notebook Undefined-Name & Makefile Parity Guards (`tests/test_linter_checker.py`, `tests/test_makefile.py`):** Added Ruff `F821` verification across all code cells in both notebooks and 3 Makefile `.PHONY`/help/TAB/dry-run parity tests (**101 passing tests**).

### Changed

- **Primary Live Benchmark VLM (`CS440_Group2_Final_Project.ipynb`, `Makefile`, `docs/MODELS_AND_EVALUATION.md`):** Upgraded the default live Gemini benchmark detector from `gemini-2.5-flash-lite` to **`gemini-3.8-flash`** (preserving `v1.1.0` `gemini-2.5-flash-lite` artifacts alongside `v1.2.0` `gemini-3.8-flash` artifacts in `outputs/` and local MLflow).

### Fixed

- **Notebook Step 7D Display Fix (`CS440_Group2_Final_Project.ipynb`, `notebooks/01_quickstart_group2.ipynb`):** Replaced undefined `show_table()` calls in Step 7D with `display(Markdown(...))` + `display(df)`.
- **Makefile & CLI Hardening (`Makefile`, `scripts/run_vlm_benchmark.py`, `scripts/sync_mlflow.py`):** Added `setup` to `.PHONY`/`help`, fixed `make baseline` (`--model-name openai/clip-vit-base-patch32`), added `.env` auto-loading via `python-dotenv`, added `tracking` to `make install-dev`, added `PYTHONPATH=src` across targets, and switched `make mlflow-ui` to `python3 -m mlflow ui`.

---

## [1.1.0] - 2026-11-26

### Added

- **Readable Executive DataFrames (`analysis/visualizer.py`, `CS440_Group2_Final_Project.ipynb`):** Added `build_taxonomy_matrix_dataframe()` (compact Model × Category recall matrices), shortened model labels (`CLIP ViT-B/32`), added `Meets <5% FPR?` alert-fatigue flags, suppressed raw console dumps via `print_summary=False`, and added structured Markdown headers for every notebook DataFrame.
- **CLIP 20% & 50% Comparison Parity (`CS440_Group2_Final_Project.ipynb`, `analysis/visualizer.py`):** Included both `linear-probe-20%` (small-split) and `linear-probe-50%` (strongest CLIP split) across RQ2 comparison tables, Pareto plots, GlitchBench RQ3 taxonomy matrices, and UISE LaTeX tables.
- **Conductor Tracks for Remaining Work (`conductor/`):** Added Track 2 (`live_experiments_and_v1_release_20261126`) and Track 3 (`final_submission_and_report_20261126`) linked to GitHub Issues `#8` and `#29`–`#32`.

- **Technical Documentation Hub (`docs/`):** Added [`docs/README.md`](docs/README.md), [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md), [`docs/DATASETS.md`](docs/DATASETS.md), [`docs/MODELS_AND_EVALUATION.md`](docs/MODELS_AND_EVALUATION.md), and [`docs/ORACLE_FSM_AND_QA.md`](docs/ORACLE_FSM_AND_QA.md) with Mermaid 12.0.0 flowcharts, class hierarchies, sequence diagrams, and FSM state graphs.
- **GlitchBench 4-Category RQ3 Support (`datasets/glitchbench.py`, `datasets/base.py`, `analysis/taxonomy.py`):** Added `export_glitchbench_category_labels()` to export `glitch-type` and `game` metadata from raw GlitchBench Parquet shards into `labels.json`, added `balanced_category_subsample()` (`21 × 4 = 84` balanced RQ3 samples across Clipping, Animation/Pose, Texture, and UI), and expanded `GlitchCategory.from_str()` keyword heuristics to map all GlitchBench `glitch-type` labels.
- **Concurrent Evaluation, Checkpointing & Run Isolation (`evaluation/evaluator.py`, `datasets/base.py`):** Added `ThreadPoolExecutor` concurrency (`max_workers`), thread-locked per-sample JSONL checkpointing and resume (`resume=True`), dataset-scoped `run_tag` output/checkpoint isolation, and `stratified_subsample()` for `VLM_EVAL_LIMIT` alignment across notebook Steps 4B–7B.
- **Multi-Dataset Notebook Check (Step 7C):** Added Step 7C in `CS440_Group2_Final_Project.ipynb` evaluating the trained 20% CLIP probe on GlitchBench and optionally evaluating RefGlitch when populated.
- **Local MLflow Experiment Tracking (`evaluation/mlflow_tracker.py`, `scripts/sync_mlflow.py`, `Makefile`):** Added optional local SQLite MLflow tracking (`sqlite:///mlruns/mlflow.db`) with `BenchmarkEvaluator(..., mlflow_tracker=...)`, idempotent artifact backfill (`make mlflow-sync`), local UI target (`make mlflow-ui`), optional `tracking` extra in `pyproject.toml`, and notebook Step 7D DataFrame sync.
- **CLIP Caching & Batched Vectorized Inference (`models/clip_baseline.py`, `utils/image_utils.py`, `CS440_Group2_Final_Project.ipynb`):** Added 3-layer CLIP caching (`local_files_only=True` HuggingFace load, process-wide `_HF_MODEL_CACHE`, and in-memory + disk `data/cache/clip_embeddings/*.npy` embedding cache), batched GPU extraction (`extract_features_batch(batch_size=32)`), vectorized NumPy `CLIPLinearProbeDetector.predict_batch()`, `with Image.open(...)` file-handle closing, and a Cell 1 dataset-download guard.
- **Expanded TDD Regression Suite (`tests/`):** Expanded the test suite to **96 passing tests** covering MLflow stub & SQLite roundtrip tracking, LaTeX escaping, Pareto layout padding/legend, `CostTracker` prefix/local-image billing, evaluator reset & `run_tag` isolation, concurrent/resumable evaluation, CLIP caching & batched parity, macOS Accelerate batch `matmul` warning suppression, GlitchBench label export & balanced subsampling, RefGlitch string booleans, qualitative/percentage VLM confidence parsing, REST/JSON/timeout Gemini retries, empty-candidate recovery, and CI stub-client parity.

### Changed

- **Gemini Live Evaluation Performance (`models/vlm_gemini.py`, `CS440_Group2_Final_Project.ipynb`):** Switched `GeminiVLMDetector` to `transport="rest"`, compressed inline image uploads to `max_dim=640` JPEG blobs (`quality=80`, ~20× smaller than default PNG), enabled deterministic JSON mode (`response_mime_type="application/json"`, `temperature=0.0`), raised request timeout to `120s` with 5-attempt exponential retry backoff, updated notebook live default to `gemini-2.5-flash-lite` (`VLM_EVAL_LIMIT = 150`, `VLM_MAX_WORKERS = 6`), and updated Cell 1 to `load_dotenv(..., override=True)`.
- **Gemini 2.5 Pricing & Thinking-Token Accounting (`evaluation/cost_tracker.py`, `models/vlm_gemini.py`):** Added `gemini-2.5-flash-lite` (`$0.10 / $0.40` per 1M tokens), updated `gemini-2.5-flash` rates (`$0.30 / $2.50` per 1M tokens), and included `thoughts_token_count` in Gemini `completion_tokens`.
- **Plot & Table Readability (`analysis/visualizer.py`):** Shortened long CLIP labels in comparison/Pareto charts and LaTeX tables (`CLIP ViT-B/32`), added non-overlapping Pareto callouts with distinct markers, top 2-column legend, and right-edge alignment/padding, wrapped category names in `plot_taxonomy_recall`, and moved bar-chart legends to `upper center`.
- **CLIP Linear Probe Stability (`models/clip_baseline.py`):** Switched `LogisticRegression` to `solver="liblinear"` and added finite-input/output guards with scoped `np.errstate` around `predict_proba()` to eliminate spurious Apple Silicon Accelerate BLAS `matmul` `RuntimeWarning`s during batched inference.

### Fixed

- **LaTeX Table Escaping (`analysis/visualizer.py`):** Escaped `%`, `_`, `&`, and `\` in `generate_uise_latex_table()` so paradigms such as `linear-probe-20%` no longer comment out table rows in LaTeX.
- **Defensive VLM Output Parsing (`models/base.py`, `models/vlm_gemini.py`):** Added `_parse_confidence()` for qualitative (`"high"`, `"medium"`, `"low"`) and percentage (`"85%"`) confidences, safe string-boolean parsing (`"false"`/`"no"`), `null` `glitch_type` → `clean` normalization, and `_extract_response_text()` fallback when Gemini returns empty candidate parts (`finish_reason=1`).
- **Missing SDK vs. Placeholder Key & CI Stub Parity (`models/base.py`):** Distinguished missing optional SDK packages from missing/placeholder (`your_*_here`) API keys in `BaseVLMDetector._require_client()`, while allowing injected stub `_client` instances to execute in minimal CI runners without optional SDKs installed.
- **Evaluator & CostTracker Bugs (`evaluation/evaluator.py`, `evaluation/cost_tracker.py`):** Reset `CostTracker` on each `evaluate()` invocation, included `GlitchCategory.OTHER` in `BenchmarkEvaluator`'s default `ErrorAnalyzer`, fixed `ModelPricing.calculate_cost()` to use `or` and apply local `image_token_cost`, and added longest-prefix lookup in `CostTracker.__init__`.
- **Dataset Loader & CLI Leakage Fixes (`datasets/refglitch.py`, `scripts/run_clip_baseline.py`):** Added `_parse_bool_label()` in `RefGlitchDataset` so `"false"`/`"0"`/`"clean"` labels parse as `False`, and updated `scripts/run_clip_baseline.py` to evaluate on a disjoint `stratified_split` held-out set.

---

## [1.0.0] - 2026-11-25

### Added

- **Completed Core Benchmark Implementation (Issues #1–#7, PRs #19–#26):**
  - **Dataset Loaders & Static-Image Filter (Issue #1, PR #20):** Implemented `BaseGlitchDataset` (`filter_by_glitch_type`, `get_distribution`, `stratified_split`), `VideoGameQABenchDataset` (JSON & Parquet), `RefGlitchDataset` (JSON & JSONL), and `scripts/filter_datasets.py` / `datasets/filtering.py` producing clean static-image directories (`1,686` VideoGameQA-Bench frames, `607` GlitchBench frames).
  - **CLIP Linear-Probe Baseline (Issue #2, PR #19):** Implemented `CLIPFeatureExtractor` (`openai/clip-vit-base-patch32` with 512-dim offline fallback), `CLIPLinearProbeDetector` (`fit` & `predict`), and Notebook Step 3 scaling experiment (`5%`, `10%`, `20%`, `50%`).
  - **Metrics, Cost Tracking & Prompt Engineering (Issues #3 & #4, PR #21):** Implemented `compute_counts` / `calculate_metrics` (`metrics.py`), `ModelPricing.calculate_cost` / `CostTracker.get_summary` (`cost_tracker.py`), and `build_prompt` / `parse_vlm_json_response` (`prompts.py`).
  - **Failure Taxonomy Error Analyzer (Issue #5, PRs #23–#24):** Implemented `ErrorAnalyzer.analyze()` with unit tests (`tests/test_error_analyzer.py`) and completed Notebook Steps 4B and 6.
  - **Two-Tier Visual QA Oracle FSM (Issue #6, PR #22):** Implemented `VisualQAOracleFSM.trigger()` and `process_sample()` plus Notebook Step 7 (`ReplayDetector`, transition traces, and 100% mutation score verification).
  - **SemVer `v1.0.0` Artifact Export (Issue #7, PR #26):** Bumped package/config version to `1.0.0` and wired Notebook Step 7B to export `v1.0.0_*.png` figures and `v1.0.0_uise_benchmark_table.tex`.
- **Shared `BaseVLMDetector` Refactor (PR #25):** Extracted common API-key resolution, client validation, and image/prompt preparation into `BaseVLMDetector` across `vlm_gemini.py`, `vlm_openai.py`, and `vlm_claude.py`, and cast CLIP linear-probe features to `np.float64`.

### Changed

- **Dataset Downloads (`scripts/download_datasets.sh`):** Skips VideoGameQA-Bench videos (~31.5 GB) and accepts a `RAW_DIR` override.
- **Evaluator Paradigm Propagation (`evaluation/evaluator.py`, `models/vlm_mock.py`):** Propagated `paradigm` into `self.detector.paradigm` during `evaluate()` and varied `MockVLMDetector` accuracy and token counts across `zero-shot`, `few-shot`, and `reference-based`.

---

## [0.2.0] - 2026-10-25

### Added

- **Interactive Jupyter Notebook Workflow (`CS440_Group2_Final_Project.ipynb`):** End-to-end executable notebook covering dataset gallery visualization, RQ1 CLIP linear-probe scaling (`5%`, `10%`, `20%`, `50%` splits), RQ2 Zero-Shot / Few-Shot / Reference-Based VLM evaluation, Cost vs. Accuracy Pareto frontier plots, and RQ3 4-category Failure Taxonomy recall charts.
- **Academic Integrity Guard (`✍️ [HUMAN-AUTHORED REPORT SECTION — NO AI]`):** Isolated human-only report placeholders in the notebook and added an automated static check (`check_notebook_academic_integrity`) enforcing CS 440's policy prohibiting AI-written report prose.
- **Semantic Versioning on Generated Artifacts (`v0.2.0`):** Added `format_semver_tag()`, `save_versioned_figure()`, and `save_versioned_latex_table()` so all evaluation JSON outputs, figures, and LaTeX tables carry explicit SemVer tags.
- **Automated Visual QA Test Oracle Finite State Machine (`src/spot_the_glitch/evaluation/fsm.py`):** Scaffolded deterministic `VisualQAOracleFSM` (`OracleState` & `OracleEvent`) with unit test coverage in `tests/test_fsm.py`.
- **Fault-Injection Mutation Testing Suite (`src/spot_the_glitch/evaluation/mutation_runner.py`):** Added `MutationTestingHarness` injecting 9 targeted mutants across metrics, FSM guards, taxonomy aliases, and cost tracking (**100.0% mutation score**).
- **Pre-Commit Linter & Static Code Checker Hooks (`.githooks/pre-commit`, `.pre-commit-config.yaml`, `scripts/lint_and_check.py`):** Automated SemVer alignment, AST syntax & secret hygiene, notebook academic integrity, `ruff`, and `pytest` checks.
- **Visualization Module (`src/spot_the_glitch/analysis/visualizer.py`):** Added dataset gallery, CLIP scaling, model comparison, Pareto frontier, taxonomy recall, and LaTeX table helpers.
- **Group 2 Team Roster, Conductor Track & Multi-Agent AI / ZenHub Setup:** Added `CLAUDE.md`, `AGENTS.md`, `GEMINI.md`, `.claude/`, `.codex/`, `.github/copilot-instructions.md`, `ClaudeVLMDetector`, `conductor/`, and `docs/AI_AND_ZENHUB_GUIDE.md`.

### Changed

- Renamed workspace directory from `Project2` to `final_project/spot-the-glitch` and configured GitHub repository [`denizin42/spot-the-glitch`](https://github.com/denizin42/spot-the-glitch).
- Updated `MockVLMDetector` to use `zlib.crc32` instead of salted Python `hash()` for deterministic cross-process reproducibility.
- Expanded `Makefile` with `make hooks`, `make fsm-test`, `make mutation-test`, and `make lint` targets, and wired static checks and mutation tests into `.github/workflows/ci.yml`.

### Fixed

- Wrapped `dotenv` import in `CS440_Group2_Final_Project.ipynb` with a safe fallback when `python-dotenv` is not installed.
- Unified markdown-fenced JSON extraction across VLM wrappers, eliminated duplicate reference image reads, added explicit UTF-8 encoding in `BenchmarkEvaluator.evaluate`, and expanded secret scanning to detect HuggingFace (`hf_`) tokens.

---

## [0.1.0] - 2026-10-25

### Added

- Initial project scaffolding for CS 440 Group 2 (*"Spot the Glitch: Can Vision-Language Models Replace Manual Visual QA in Games?"*, targeting ICSE 2027 UISE Workshop).
- Dataset loaders (`VideoGameQADataset`, `GlitchBenchDataset`, `RefGlitchDataset`, and synthetic `SampleGlitchDataset` with 7 built-in test fixtures across `clean`, `clipping`, `animation_pose`, `texture`, and `ui`).
- Lightweight `CLIPLinearProbeDetector` baseline and `GeminiVLMDetector` / `OpenAIVLMDetector` / `MockVLMDetector` wrappers.
- Core evaluation metrics (`calculate_metrics`), `CostTracker`, and `ErrorAnalyzer`.

[Unreleased]: https://github.com/denizin42/spot-the-glitch/compare/v1.1.0...HEAD
[1.1.0]: https://github.com/denizin42/spot-the-glitch/compare/v1.0.0...v1.1.0
[1.0.0]: https://github.com/denizin42/spot-the-glitch/compare/v0.2.0...v1.0.0
[0.2.0]: https://github.com/denizin42/spot-the-glitch/compare/v0.1.0...v0.2.0
[0.1.0]: https://github.com/denizin42/spot-the-glitch/releases/tag/v0.1.0
