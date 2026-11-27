# Results, Reproduction & Interpretation Guide

> **⚠️ CS 440 Academic Integrity Reminder (Issue #8):** This document is a **factual engineering reference** for Group 2 teammates (`@denizin42`, `@RichardsonJC`, `@chris-mills03`) explaining where artifacts live, how to reproduce or inspect runs, and how each metric is defined. Per CS 440 course policy, **all prose in the final IEEE report and `✍️ [HUMAN-AUTHORED REPORT SECTION — NO AI]` notebook cells must be written 100% by humans**—do not copy or paraphrase text from this guide into the report.

---

## 1. Fast Path: Inspect Existing `v1.3.0` Results Without an API Key

You do **not** need a `GEMINI_API_KEY` or `OPENAI_API_KEY` to inspect every saved experiment, figure, LaTeX table, and GenAI trace:

1. **Launch the local MLflow UI (45 saved runs + 13 GenAI traces across Gemini, OpenAI, & Anthropic Claude):**

```bash
make mlflow-ui
# Runs & metrics:   http://127.0.0.1:5000/#/experiments/1/runs
# GenAI trace view: http://127.0.0.1:5000/#/experiments/1/overview?workflowType=genai
```

2. **Open the publication figures (`reports/figures/`):**
   - [`v1.3.0_dataset_gallery.png`](../reports/figures/v1.3.0_dataset_gallery.png) — Sample clean vs. glitched frames across datasets
   - [`v1.3.0_rq1_clip_probe_scaling.png`](../reports/figures/v1.3.0_rq1_clip_probe_scaling.png) — RQ1 CLIP linear-probe scaling (`5%`, `10%`, `20%`, `50%`)
   - [`v1.3.0_rq2_model_comparison.png`](../reports/figures/v1.3.0_rq2_model_comparison.png) — RQ2 Accuracy, FPR (with `< 5%` target line), and F1 comparison
   - [`v1.3.0_rq2_cost_vs_accuracy_pareto.png`](../reports/figures/v1.3.0_rq2_cost_vs_accuracy_pareto.png) — RQ2 Cost per 1k Frames (log scale) vs. Accuracy Pareto frontier
   - [`v1.3.0_rq3_taxonomy_recall.png`](../reports/figures/v1.3.0_rq3_taxonomy_recall.png) — RQ3 GlitchBench 4-category per-defect recall heatmap/bars
   - [`v1.3.0_tuning_progression.png`](../reports/figures/v1.3.0_tuning_progression.png) — Step 6B 3-step zero-leakage tuning progression (`[C, thr]` + `ΔAcc`/`ΔFPR`)
   - [`v1.3.0_all_vs_all_matrix.png`](../reports/figures/v1.3.0_all_vs_all_matrix.png) — Step 7A All-vs-All standalone + Stage 1 × Stage 2 FSM matrix (with `★` true-best marker)
   - [`v1.3.0_fsm_triage_and_matrix.png`](../reports/figures/v1.3.0_fsm_triage_and_matrix.png) — Step 7A 2-panel FSM triage funnel + ranked Top-8 Stage 1 × Stage 2 combinations

3. **Inspect the ready-to-paste IEEEtran LaTeX tables (`reports/tables/`) & paper scaffold (`reports/paper/`):**
   - [`v1.3.0_uise_benchmark_table.tex`](../reports/tables/v1.3.0_uise_benchmark_table.tex) — Primary `v1.3.0` table (`CLIP`, `gemini-3.8-flash`, `gpt-6-luna`, calibrated probes, & Best Observed FSM)
   - [`v1.2.0_uise_benchmark_table.tex`](../reports/tables/v1.2.0_uise_benchmark_table.tex) & [`v1.1.0_uise_benchmark_table.tex`](../reports/tables/v1.1.0_uise_benchmark_table.tex) — Preserved prior-release tables
   - [`reports/paper/main.tex`](../reports/paper/main.tex) — Prose-free `IEEEtran` LaTeX template wired to `v1.3.0` figures & tables for 100% human authoring (Issue #8)

4. **Verify all automated tests & mutation gates locally (offline, `$0.00`):**

```bash
make lint           # SemVer, AST syntax, secret scan, academic integrity guard, ruff, pytest (132 tests)
make mutation-test  # 9/9 (100%) injected software mutants killed
```

---

## 2. How to Re-Run the Code (Cached Replay, Offline Mock, vs. Live API)

In [`CS440_Group2_Final_Project.ipynb`](../CS440_Group2_Final_Project.ipynb) **Step 4B (Cell 10)**, each provider (`GEMINI`, `OPENAI`, `CLAUDE`) has a `USE_LIVE_*` toggle and reads its key from `.env`:

| Mode | `.env` Key | `USE_LIVE_*` Flag | Behavior | Cost |
| :--- | :--- | :---: | :--- | :---: |
| **Cached Team Replay** *(Default when key unset or `False`)* | Unset / commented out | `False` (or `True` without key) | Automatically replays saved `outputs/eval_v1.3.0_*.json` or `outputs/.ckpt_v1.3.0_*.jsonl` via `SavedEvalReplayDetector` (works for `gemini-3.8-flash`, `gpt-6-luna`, and `claude-sonnet-5-5` across teammates) | **`$0.00`** |
| **Live API Evaluation** | Valid key set in `.env` | `True` | Calls the live provider API with `VLM_RESUME_CHECKPOINT = True` (resumes any completed frames from `.ckpt_v1.3.0_*.jsonl`) | Paid (new frames only) |
| **Offline Synthetic Mock** | Unset | Any (no saved files) | Falls back to deterministic `MockVLMDetector` | **`$0.00`** |

### Option A: Zero-Cost Cached Replay or Offline CLI (`$0.00`, No API Key Required)

Run [`CS440_Group2_Final_Project.ipynb`](../CS440_Group2_Final_Project.ipynb) with `USE_LIVE_GEMINI = False`, `USE_LIVE_OPENAI = False`, `USE_LIVE_CLAUDE = False` (or leave `.env` keys commented out) to replay all saved `v1.3.0` results across every chart and table, or run individual CLI scripts:

```bash
make baseline                                                                    # CLIP linear probe (20% split)
python3 scripts/run_vlm_benchmark.py --mock --model mock-vlm --paradigm zero-shot
make smoke-test                                                                  # End-to-end offline smoke test
make analysis                                                                    # Failure taxonomy + LaTeX table
```

### Option B: Live API Reproduction (`GEMINI_API_KEY` / `OPENAI_API_KEY` / `ANTHROPIC_API_KEY`)

1. Copy `.env.example` to `.env` and uncomment/set the key(s) you want to run live:
   - `GEMINI_API_KEY=<your-key>` (`gemini-3.8-flash`)
   - `OPENAI_API_KEY=<your-key>` (`gpt-6-luna`)
   - `ANTHROPIC_API_KEY=<your-key>` (`claude-sonnet-5-5`)
2. In [`CS440_Group2_Final_Project.ipynb`](../CS440_Group2_Final_Project.ipynb) **Step 4B (Cell 10)**, set `USE_LIVE_GEMINI = True`, `USE_LIVE_OPENAI = True`, and/or `USE_LIVE_CLAUDE = True` (`VLM_EVAL_LIMIT = 150`, `VLM_MAX_WORKERS = 6`, `VLM_RESUME_CHECKPOINT = True`).
3. Or run a single paradigm via CLI:

```bash
python3 scripts/run_vlm_benchmark.py --model gemini-3.8-flash --paradigm reference-based
make mlflow-sync    # Sync outputs/eval_v1.3.0_*.json + figures + tables into mlruns/mlflow.db
make mlflow-trace   # Send 1 live traced FSM prediction (CLIP -> VLM) into MLflow GenAI Traces
```

---

## 3. Metric Definitions & How to Interpret Them

All binary classification metrics are implemented in [`src/spot_the_glitch/evaluation/metrics.py`](../src/spot_the_glitch/evaluation/metrics.py) (verified by 9/9 mutation tests):

| Metric | Formula | Practical QA Meaning |
| :--- | :--- | :--- |
| **Accuracy** | `(TP + TN) / (TP + TN + FP + FN)` | Overall fraction of frames classified correctly (clean vs. glitched). |
| **FPR** (False Positive Rate) | `FP / (FP + TN)` | Fraction of **clean** frames wrongly flagged as glitches. High FPR causes **developer alert fatigue**. Target threshold: **strict `FPR < 5%`** (e.g., `1/20 = 5.0%` fails). **Unavailable (`N/A`)** on GlitchBench's all-positive frames (`FP + TN = 0`). |
| **FNR** (False Negative Rate) | `FN / (FN + TP)` | Fraction of **real glitches** missed by the detector (`1 - Recall`). |
| **Precision** | `TP / (TP + FP)` | Fraction of flagged alerts that are genuine glitches. |
| **Recall** (TPR) | `TP / (TP + FN)` | Fraction of true glitches caught. On **GlitchBench RQ3** (`n=84`, 21 per category, all glitched), this measures **binary detection recall grouped by ground-truth defect category** (whether a glitched frame is flagged as glitched, not multi-class category classification accuracy). |
| **F1 Score** | `2 * (Prec * Rec) / (Prec + Rec)` | Harmonic mean balancing Precision and Recall. |
| **Cost / 1k Frames** | `(total_cost_usd / n) * 1000` | Estimated USD to evaluate 1,000 gameplay frames (from `CostTracker`, including input/output/thinking tokens for VLMs or `$0.005/1k` local compute for CLIP). |
| **Mutation Score** | `killed_mutants / total_mutants` | Fault-injection test oracle strength (`9/9 = 100%` in `mutation_runner.py`). |

---

## 4. Verified Benchmark Results Reference (`v1.3.0`, `v1.2.0`, & `v1.1.0`)

### RQ1 & RQ2 — VideoGameQA-Bench (`n = 150` Stratified Static Images, Binary Clean vs. Glitch)

Source artifacts: [`v1.3.0_uise_benchmark_table.tex`](../reports/tables/v1.3.0_uise_benchmark_table.tex), [`v1.2.0_uise_benchmark_table.tex`](../reports/tables/v1.2.0_uise_benchmark_table.tex), [`v1.1.0_uise_benchmark_table.tex`](../reports/tables/v1.1.0_uise_benchmark_table.tex), [`v1.3.0_rq2_model_comparison.png`](../reports/figures/v1.3.0_rq2_model_comparison.png), [`v1.3.0_rq2_cost_vs_accuracy_pareto.png`](../reports/figures/v1.3.0_rq2_cost_vs_accuracy_pareto.png).

| Release | Model / Baseline | Paradigm | Acc (%) | FPR (%) | Meets `< 5%` FPR? | F1 | Cost / 1k ($) |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| `v1.2.0` | `CLIP ViT-B/32` | `linear-probe-20%` | 68.0 | 49.3 | No | 0.73 | `$0.0050` |
| `v1.2.0` | `CLIP ViT-B/32` | `linear-probe-50%` | 73.3 | 35.2 | No | 0.76 | `$0.0050` |
| `v1.2.0` | `SigLIP-base-p16` | `linear-probe-20%` | 63.3 | 57.8 | No | 0.70 | `$0.0050` |
| `v1.2.0` | `SigLIP-base-p16` | `linear-probe-50%` | 65.3 | 59.2 | No | 0.73 | `$0.0050` |
| `v1.1.0` | `gemini-2.5-flash-lite` | `zero-shot` | 67.3 | 16.9 | No | 0.63 | `$0.0640` |
| `v1.1.0` | `gemini-2.5-flash-lite` | `few-shot` | 52.7 | **1.4** | **Yes** | 0.20 | `$0.1180` |
| `v1.1.0` | `gemini-2.5-flash-lite` | `reference-based` | 61.3 | 12.7 | No | 0.51 | `$0.2420` |
| `v1.2.0` | `gpt-6-luna` | `zero-shot` | 58.0 | 42.2 | No | 0.59 | `$0.2590` |
| `v1.2.0` | `gpt-6-luna` | `few-shot` | 58.7 | 39.4 | No | 0.59 | `$0.2330` |
| `v1.2.0` | `gpt-6-luna` | `reference-based` | 64.0 | 40.8 | No | 0.67 | `$0.2650` |
| `v1.2.0` | `gemini-3.8-flash` | `zero-shot` | 72.0 | 43.7 | No | 0.76 | `$1.1340` |
| `v1.2.0` | `gemini-3.8-flash` | `few-shot` | 72.7 | 43.7 | No | 0.77 | `$1.3780` |
| `v1.2.0` | `gemini-3.8-flash` | `reference-based` | **74.0** | 38.0 | No | **0.77** | `$1.2370` |
| `v1.3.0` | `claude-sonnet-5-5` | `zero-shot` | 70.0 | 47.9 | No | 0.75 | `$6.4910` |
| `v1.3.0` | `claude-sonnet-5-5` | `few-shot` | 71.3 | 46.5 | No | 0.76 | `$8.5950` |
| `v1.3.0` | `claude-sonnet-5-5` | `reference-based` | 64.7 | 31.0 | No | 0.64 | `$8.1950` |

### RQ3 — GlitchBench 4-Category Failure Taxonomy (`n = 84` Balanced, 21 Frames per Category)

Source artifacts: `outputs/eval_v1.3.0_glitchbench_*.json`, `outputs/eval_v1.2.0_glitchbench_*.json`, `outputs/eval_v1.1.0_glitchbench_*.json`, [`v1.3.0_rq3_taxonomy_recall.png`](../reports/figures/v1.3.0_rq3_taxonomy_recall.png).

| Release | Model / Baseline | Paradigm | Clipping (%) | Animation/Pose (%) | Texture (%) | UI (%) | Macro Avg Recall (%) |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| `v1.2.0` | `CLIP ViT-B/32` | `linear-probe-20%` | 47.6 | 57.1 | 28.6 | 57.1 | 47.6 |
| `v1.2.0` | `CLIP ViT-B/32` | `linear-probe-50%` | 61.9 | 66.7 | 61.9 | 66.7 | 64.3 |
| `v1.2.0` | `SigLIP-base-p16` | `linear-probe-20%` | 66.7 | 57.1 | 71.4 | 66.7 | 65.5 |
| `v1.2.0` | `SigLIP-base-p16` | `linear-probe-50%` | 66.7 | 38.1 | 61.9 | 61.9 | 57.2 |
| `v1.1.0` | `gemini-2.5-flash-lite` | `zero-shot` | 33.3 | 57.1 | 28.6 | 42.9 | 40.5 |
| `v1.1.0` | `gemini-2.5-flash-lite` | `few-shot` | 9.5 | 4.8 | 19.0 | 28.6 | 15.5 |
| `v1.1.0` | `gemini-2.5-flash-lite` | `reference-based` | 42.9 | 42.9 | 38.1 | 57.1 | 45.2 |
| `v1.2.0` | `gpt-6-luna` | `zero-shot` | 47.6 | 52.4 | 61.9 | 66.7 | 57.2 |
| `v1.2.0` | `gpt-6-luna` | `few-shot` | 33.3 | 47.6 | 61.9 | 66.7 | 52.4 |
| `v1.2.0` | `gpt-6-luna` | `reference-based` | 42.9 | 52.4 | 61.9 | 66.7 | 56.0 |
| `v1.2.0` | `gemini-3.8-flash` | `zero-shot` | 57.1 | 76.2 | 85.7 | 85.7 | 76.2 |
| `v1.2.0` | `gemini-3.8-flash` | `few-shot` | **76.2** | **85.7** | **95.2** | 81.0 | **84.5** |
| `v1.2.0` | `gemini-3.8-flash` | `reference-based` | **76.2** | **85.7** | **95.2** | 81.0 | **84.5** |
| `v1.3.0` | `claude-sonnet-5-5` | `zero-shot` | 66.7 | 81.0 | 90.5 | 81.0 | 79.8 |
| `v1.3.0` | `claude-sonnet-5-5` | `few-shot` | 61.9 | 81.0 | 90.5 | 61.9 | 73.8 |
| `v1.3.0` | `claude-sonnet-5-5` | `reference-based` | 42.9 | 47.6 | 66.7 | 57.1 | 53.6 |

---

## 5. Figure-to-Report Section Map

| Report Section / RQ | Primary Figure / Table | Supporting Code Module |
| :--- | :--- | :--- |
| **Dataset Overview** | `reports/figures/v1.3.0_dataset_gallery.png` | `src/spot_the_glitch/datasets/` |
| **RQ1 (CLIP Scaling vs. VLMs)** | `reports/figures/v1.3.0_rq1_clip_probe_scaling.png` | `src/spot_the_glitch/models/clip_baseline.py` |
| **RQ2 (FPR & Cost Pareto)** | `v1.3.0_rq2_model_comparison.png`, `v1.3.0_rq2_cost_vs_accuracy_pareto.png`, `v1.3.0_uise_benchmark_table.tex` | `src/spot_the_glitch/evaluation/metrics.py`, `cost_tracker.py` |
| **RQ3 (Failure Taxonomy)** | `reports/figures/v1.3.0_rq3_taxonomy_recall.png` | `src/spot_the_glitch/analysis/error_analyzer.py`, `taxonomy.py` |
| **Zero-Leakage Calibration & Tuning** | `reports/figures/v1.3.0_tuning_progression.png` | `src/spot_the_glitch/models/clip_baseline.py`, `prompts.py` |
| **Two-Tier Oracle & QA Gates** | `v1.3.0_all_vs_all_matrix.png`, `v1.3.0_fsm_triage_and_matrix.png`, FSM diagram in [`docs/ORACLE_FSM_AND_QA.md`](./ORACLE_FSM_AND_QA.md), MLflow traces in `make mlflow-ui` | `src/spot_the_glitch/evaluation/fsm.py`, `mutation_runner.py` |

---

## 6. Controlled Tuning Ablation Log (`VideoGameQA-Bench`, `n = 150` Held-Out)

All hyperparameters (`C` and `decision_threshold`) are selected strictly via 5-fold cross-validation on `train_pool` (`n = 843`, zero overlap with the `150` held-out frames):

| Step | Configuration | Selected Params | Acc (%) | FPR (%) | `< 5%` FPR? | Recall (%) | F1 | GlitchBench Macro (%) | Cost / 1k ($) |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Baseline | `CLIP ViT-B/32` (`50%`) | `C=1.0, thr=0.50` | 73.3 | 35.2 | No | 81.0 | 0.762 | 64.3 | `$0.005` |
| **Step 1a** | **`CLIP ViT-B/32` (`calibrated-fpr5`)** | `C=5.0, thr=0.66` | **84.7** | **1.4** | **Yes** | 72.2 | **0.832** | 46.4 | `$0.005` |
| **Step 1b** | **`CLIP ViT-B/32` (`calibrated-maxf1`)** | `C=20.0, thr=0.50` | **90.0** | 5.6 | No | 86.1 | **0.901** | 61.9 | `$0.005` |
| **Step 2a** | **`CLIP+SigLIP (1280d)` (`calibrated-fpr5`)** | `C=20.0, thr=0.79` | **84.0** | **2.8** | **Yes** | 72.2 | **0.826** | 39.3 | `$0.005` |
| **Step 2b** | **`CLIP+SigLIP (1280d)` (`calibrated-maxf1`)** | `C=10.0, thr=0.50` | **91.3** | 7.0 | No | 89.9 | **0.916** | 63.1 | `$0.005` |
| **Step 2c** | **Two-Tier FSM (`CLIP+SigLIP` → `gemini-3.8-flash`)** | `39.3%` escalated | **82.7** | **0.0** | **Yes** | 67.1 | **0.803** | — | `$0.486` |
| **Step 2d** | **Two-Tier FSM (`CLIP+SigLIP` → `gpt-6-luna`)** | `39.3%` escalated | **75.3** | **0.0** | **Yes** | 53.2 | **0.694** | — | `$0.104` |
| **Step 3a** | **`gpt-6-luna` (`conservative` prompt)** | Low-FPR prompt | 58.0 | 22.5 | No | 40.5 | 0.504 | — | `$0.276` |
| **Step 3b** | **`gemini-3.8-flash` (`conservative` prompt)** | Low-FPR prompt | 71.3 | 36.6 | No | 78.5 | 0.743 | — | `$1.368` |
| **Step 3c** | **`claude-sonnet-5-5` (`conservative` prompt)** | Low-FPR prompt | 58.0 | 36.6 | No | 53.2 | 0.571 | — | `$7.603` |

### Top Two-Tier FSM Combinations (`VisualQAOracleFSM`, `min_alert_confidence=0.75`, `clip_clean_threshold=0.50`)

Evaluated across all 32 Stage 1 × Stage 2 combinations on held-out VideoGameQA-Bench (`n = 150`, `$0.00` via `ReplayDetector`):

| Rank | Stage 1 (Local Gate) | Stage 2 (Cloud VLM) | Escalated (%) | Acc (%) | FPR (%) | `< 5%` FPR? | Recall (%) | F1 | Est. $/1k |
| :---: | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **1** | **`CLIP+SigLIP cal-fpr5`** | **`gemini-3.8-flash (few-shot)`** | 52.0 | **91.3** | **0.0** | **Yes** | **83.5** | **0.910** | **`$0.722`** |
| **2** | **`CLIP+SigLIP cal-fpr5`** | **`gemini-3.8-flash (zero-shot)`** | 52.0 | **90.7** | **0.0** | **Yes** | 82.3 | **0.903** | **`$0.595`** |
| **3** | `CLIP+SigLIP cal-fpr5` | `gemini-3.8-flash (ref)` | 52.0 | 90.0 | 1.4 | Yes | 82.3 | 0.896 | `$0.648` |
| **4** | `CLIP+SigLIP cal-maxf1` | `gemini-3.8-flash (few-shot)` | 50.7 | 90.0 | 0.0 | Yes | 81.0 | 0.895 | `$0.703` |
| **5** | `CLIP cal-maxf1` | `gemini-3.8-flash (ref)` | 48.0 | 88.7 | 0.0 | Yes | 78.5 | 0.879 | `$0.599` |
| **6** | `CLIP cal-fpr5` | `gemini-3.8-flash (ref)` | 46.7 | 85.3 | 0.0 | Yes | 72.2 | 0.838 | `$0.582` |

### Calibration & Paradigm Tag Glossary

| Tag / Parameter | Definition |
| :--- | :--- |
| **`C` (Regularization)** | Inverse L2 penalty in `LogisticRegression`. Default `C=1.0` over-regularizes small L2-normalized embeddings; higher `C` (`5.0`–`20.0`) allows finer linear boundaries. |
| **`thr` (`decision_threshold`)** | Minimum predicted glitch probability required to flag a frame (`0.50` default). Higher `thr` lowers FPR at the cost of some recall. |
| **`calibrated-fpr5`** | `fit_calibrated(..., target_fpr=0.05)`: 5-fold CV strictly on `train_pool` selecting `(C, thr)` maximizing out-of-fold F1 subject to strict `FPR < 5%`. |
| **`calibrated-maxf1`** | `fit_calibrated(..., target_fpr=None)`: 5-fold CV strictly on `train_pool` sweeping `C` and `thr ∈ [0.30, 0.90]` to maximize out-of-fold F1 (no FPR cap). |
| **`clip-siglip-1280d` (`fused-calibrated-*`)** | Same calibration modes over horizontally concatenated `CLIP ViT-B/32` (`512`-dim) + `SigLIP-base-p16` (`768`-dim) = `1280`-dim embeddings. |
| **`conservative`** | `CONSERVATIVE_SYSTEM_PROMPT` in `prompts.py`: instructs VLMs to default to `is_glitched: false` unless objective rendering/physics defect evidence is present (target `< 5%` FPR). |

