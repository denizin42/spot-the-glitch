# Results, Reproduction & Interpretation Guide

> **⚠️ CS 440 Academic Integrity Reminder (Issue #8):** This document is a **factual engineering reference** for Group 2 teammates (`@denizin42`, `@RichardsonJC`, `@chris-mills03`) explaining where artifacts live, how to reproduce or inspect runs, and how each metric is defined. Per CS 440 course policy, **all prose in the final IEEE report and `✍️ [HUMAN-AUTHORED REPORT SECTION — NO AI]` notebook cells must be written 100% by humans**—do not copy or paraphrase text from this guide into the report.

---

## 1. Fast Path: Inspect Existing `v1.2.0` Results Without an API Key

You do **not** need a `GEMINI_API_KEY` or paid API calls to inspect every saved experiment, figure, LaTeX table, and GenAI trace:

1. **Launch the local MLflow UI (16 saved runs + GenAI trace):**

```bash
make mlflow-ui
# Runs & metrics:   http://127.0.0.1:5000/#/experiments/1/runs
# GenAI trace view: http://127.0.0.1:5000/#/experiments/1/overview?workflowType=genai
```

2. **Open the publication figures (`reports/figures/`):**
   - [`v1.2.0_dataset_gallery.png`](../reports/figures/v1.2.0_dataset_gallery.png) — Sample clean vs. glitched frames across datasets
   - [`v1.2.0_rq1_clip_probe_scaling.png`](../reports/figures/v1.2.0_rq1_clip_probe_scaling.png) — RQ1 CLIP linear-probe scaling (`5%`, `10%`, `20%`, `50%`)
   - [`v1.2.0_rq2_model_comparison.png`](../reports/figures/v1.2.0_rq2_model_comparison.png) — RQ2 Accuracy, FPR (with `< 5%` target line), and F1 comparison
   - [`v1.2.0_rq2_cost_vs_accuracy_pareto.png`](../reports/figures/v1.2.0_rq2_cost_vs_accuracy_pareto.png) — RQ2 Cost per 1k Frames (log scale) vs. Accuracy Pareto frontier
   - [`v1.2.0_rq3_taxonomy_recall.png`](../reports/figures/v1.2.0_rq3_taxonomy_recall.png) — RQ3 GlitchBench 4-category per-defect recall heatmap/bars

3. **Inspect the ready-to-paste IEEEtran LaTeX tables (`reports/tables/`):**
   - [`v1.2.0_uise_benchmark_table.tex`](../reports/tables/v1.2.0_uise_benchmark_table.tex) — Primary `v1.2.0` table (`CLIP` vs. `gemini-3.8-flash`)
   - [`v1.1.0_uise_benchmark_table.tex`](../reports/tables/v1.1.0_uise_benchmark_table.tex) — Prior `v1.1.0` table (`CLIP` vs. `gemini-2.5-flash-lite`)

4. **Verify all automated tests & mutation gates locally (offline, `$0.00`):**

```bash
make lint           # SemVer, AST syntax, secret scan, academic integrity guard, ruff, pytest (112 tests)
make mutation-test  # 9/9 (100%) injected software mutants killed
```

---

## 2. How to Re-Run the Code (Offline vs. Live API)

### Option A: Offline Simulation (`$0.00`, No API Key Required)

Run the full Jupyter notebook [`CS440_Group2_Final_Project.ipynb`](../CS440_Group2_Final_Project.ipynb) with `USE_LIVE_GEMINI = False` (uses deterministic `MockVLMDetector`), or run individual CLI scripts:

```bash
make baseline                                                                    # CLIP linear probe (20% split)
python3 scripts/run_vlm_benchmark.py --mock --model mock-vlm --paradigm zero-shot
make analysis                                                                    # Failure taxonomy + LaTeX table
```

### Option B: Live Gemini API Reproduction (`~$0.88` for full `v1.2.0` sweep)

1. Copy `.env.example` to `.env` and uncomment/set `GEMINI_API_KEY=<your-key>`.
2. In [`CS440_Group2_Final_Project.ipynb`](../CS440_Group2_Final_Project.ipynb) Step 4B & Step 6, set `USE_LIVE_GEMINI = True` (default model: `gemini-3.8-flash`, `VLM_EVAL_LIMIT = 150`, `VLM_MAX_WORKERS = 6`, `VLM_RESUME_CHECKPOINT = True`).
3. Or run a single paradigm via CLI:

```bash
python3 scripts/run_vlm_benchmark.py --model gemini-3.8-flash --paradigm reference-based
make mlflow-sync    # Sync outputs/eval_v1.2.0_*.json + figures + tables into mlruns/mlflow.db
make mlflow-trace   # Send 1 live traced FSM prediction (CLIP -> Gemini) into MLflow GenAI Traces
```

---

## 3. Metric Definitions & How to Interpret Them

All binary classification metrics are implemented in [`src/spot_the_glitch/evaluation/metrics.py`](../src/spot_the_glitch/evaluation/metrics.py) (verified by 9/9 mutation tests):

| Metric | Formula | Practical QA Meaning |
| :--- | :--- | :--- |
| **Accuracy** | `(TP + TN) / (TP + TN + FP + FN)` | Overall fraction of frames classified correctly (clean vs. glitched). |
| **FPR** (False Positive Rate) | `FP / (FP + TN)` | Fraction of **clean** frames wrongly flagged as glitches. High FPR causes **developer alert fatigue**. Target threshold: **`FPR < 5%`**. |
| **FNR** (False Negative Rate) | `FN / (FN + TP)` | Fraction of **real glitches** missed by the detector (`1 - Recall`). |
| **Precision** | `TP / (TP + FP)` | Fraction of flagged alerts that are genuine glitches. |
| **Recall** (TPR) | `TP / (TP + FN)` | Fraction of true glitches caught. On **GlitchBench RQ3** (all samples are glitched), per-category Recall is the primary metric. |
| **F1 Score** | `2 * (Prec * Rec) / (Prec + Rec)` | Harmonic mean balancing Precision and Recall. |
| **Cost / 1k Frames** | `(total_cost_usd / n) * 1000` | Estimated USD to evaluate 1,000 gameplay frames (from `CostTracker`, including input/output/thinking tokens for VLMs or `$0.005/1k` local compute for CLIP). |
| **Mutation Score** | `killed_mutants / total_mutants` | Fault-injection test oracle strength (`9/9 = 100%` in `mutation_runner.py`). |

---

## 4. Verified Benchmark Results Reference (`v1.2.0` & `v1.1.0`)

### RQ1 & RQ2 — VideoGameQA-Bench (`n = 150` Stratified Static Images, Binary Clean vs. Glitch)

Source artifacts: [`v1.2.0_uise_benchmark_table.tex`](../reports/tables/v1.2.0_uise_benchmark_table.tex), [`v1.1.0_uise_benchmark_table.tex`](../reports/tables/v1.1.0_uise_benchmark_table.tex), [`v1.2.0_rq2_model_comparison.png`](../reports/figures/v1.2.0_rq2_model_comparison.png), [`v1.2.0_rq2_cost_vs_accuracy_pareto.png`](../reports/figures/v1.2.0_rq2_cost_vs_accuracy_pareto.png).

| Release | Model / Baseline | Paradigm | Acc (%) | FPR (%) | Meets `< 5%` FPR? | F1 | Cost / 1k ($) |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| `v1.2.0` | `CLIP ViT-B/32` | `linear-probe-20%` | 68.0 | 49.3 | No | 0.73 | `$0.0050` |
| `v1.2.0` | `CLIP ViT-B/32` | `linear-probe-50%` | 73.3 | 35.2 | No | 0.76 | `$0.0050` |
| `v1.1.0` | `gemini-2.5-flash-lite` | `zero-shot` | 67.3 | 16.9 | No | 0.63 | `$0.0640` |
| `v1.1.0` | `gemini-2.5-flash-lite` | `few-shot` | 52.7 | **1.4** | **Yes** | 0.20 | `$0.1180` |
| `v1.1.0` | `gemini-2.5-flash-lite` | `reference-based` | 61.3 | 12.7 | No | 0.51 | `$0.2420` |
| `v1.2.0` | `gemini-3.8-flash` | `zero-shot` | 72.0 | 43.7 | No | 0.76 | `$1.1340` |
| `v1.2.0` | `gemini-3.8-flash` | `few-shot` | 72.7 | 43.7 | No | 0.77 | `$1.3780` |
| `v1.2.0` | `gemini-3.8-flash` | `reference-based` | **74.0** | 38.0 | No | **0.77** | `$1.2370` |

### RQ3 — GlitchBench 4-Category Failure Taxonomy (`n = 84` Balanced, 21 Frames per Category)

Source artifacts: `outputs/eval_v1.2.0_glitchbench_*.json`, `outputs/eval_v1.1.0_glitchbench_*.json`, [`v1.2.0_rq3_taxonomy_recall.png`](../reports/figures/v1.2.0_rq3_taxonomy_recall.png).

| Release | Model / Baseline | Paradigm | Clipping (%) | Animation/Pose (%) | Texture (%) | UI (%) | Macro Avg Recall (%) |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| `v1.2.0` | `CLIP ViT-B/32` | `linear-probe-20%` | 47.6 | 57.1 | 28.6 | 57.1 | 47.6 |
| `v1.2.0` | `CLIP ViT-B/32` | `linear-probe-50%` | 61.9 | 66.7 | 61.9 | 66.7 | 64.3 |
| `v1.1.0` | `gemini-2.5-flash-lite` | `zero-shot` | 33.3 | 57.1 | 28.6 | 42.9 | 40.5 |
| `v1.1.0` | `gemini-2.5-flash-lite` | `few-shot` | 9.5 | 4.8 | 19.0 | 28.6 | 15.5 |
| `v1.1.0` | `gemini-2.5-flash-lite` | `reference-based` | 42.9 | 42.9 | 38.1 | 57.1 | 45.2 |
| `v1.2.0` | `gemini-3.8-flash` | `zero-shot` | 57.1 | 76.2 | 85.7 | 85.7 | 76.2 |
| `v1.2.0` | `gemini-3.8-flash` | `few-shot` | **76.2** | **85.7** | **95.2** | 81.0 | **84.5** |
| `v1.2.0` | `gemini-3.8-flash` | `reference-based` | **76.2** | **85.7** | **95.2** | 81.0 | **84.5** |

---

## 5. Figure-to-Report Section Map

| Report Section / RQ | Primary Figure / Table | Supporting Code Module |
| :--- | :--- | :--- |
| **Dataset Overview** | `reports/figures/v1.2.0_dataset_gallery.png` | `src/spot_the_glitch/datasets/` |
| **RQ1 (CLIP Scaling vs. VLMs)** | `reports/figures/v1.2.0_rq1_clip_probe_scaling.png` | `src/spot_the_glitch/models/clip_baseline.py` |
| **RQ2 (FPR & Cost Pareto)** | `v1.2.0_rq2_model_comparison.png`, `v1.2.0_rq2_cost_vs_accuracy_pareto.png`, `v1.2.0_uise_benchmark_table.tex` | `src/spot_the_glitch/evaluation/metrics.py`, `cost_tracker.py` |
| **RQ3 (Failure Taxonomy)** | `reports/figures/v1.2.0_rq3_taxonomy_recall.png` | `src/spot_the_glitch/analysis/error_analyzer.py`, `taxonomy.py` |
| **Two-Tier Oracle & QA Gates** | FSM diagram in [`docs/ORACLE_FSM_AND_QA.md`](./ORACLE_FSM_AND_QA.md), MLflow trace in `make mlflow-ui` | `src/spot_the_glitch/evaluation/fsm.py`, `mutation_runner.py` |

---

## 6. Important Experimental Caveats to Keep in Mind

1. **Two Distinct Benchmarks for Different Questions:**
   - **VideoGameQA-Bench** (`n = 150` stratified sample from 843 static images) contains **both clean and glitched** frames, so it evaluates **Accuracy, FPR, and F1** (RQ1 & RQ2). Its raw metadata only provides binary clean/glitch labels, not the 4 UISE defect categories.
   - **GlitchBench** (`n = 84` balanced, 21 per category) contains **only glitched** frames with 4-category labels (`clipping`, `animation_pose`, `texture`, `ui`), so it evaluates **per-category Recall** (RQ3), **not** FPR.
2. **Precision/FPR vs. Recall/Cost Trade-Off Across Model Tiers (`v1.1.0` vs. `v1.2.0`):**
   - `v1.1.0` `gemini-2.5-flash-lite` (`few-shot`) was the **only** configuration meeting `FPR < 5%` (`1.4% FPR` at `$0.118/1k`), but at very low sensitivity (`0.20 F1`, `15.5%` GlitchBench recall).
   - `v1.2.0` `gemini-3.8-flash` achieved much stronger detection (`74.0%` Acc, `0.77 F1`, `84.5%` GlitchBench macro recall, `95.2%` on Texture), but at higher FPR (`38.0%–43.7%`) and higher inference cost (`$1.13–$1.38/1k`, ~`227x–276x` CLIP).
   - Together, these two points directly explain the engineering motivation behind the **two-tier `VisualQAOracleFSM`** (cheap CLIP pre-filter + VLM escalation + confidence-gated alert suppression).
3. **`RefGlitch` HuggingFace Access:** `asgaardlab/RefGlitch` is a gated repository (`401 GatedRepoError`), so `reference-based` evaluations pair frames with intra-dataset clean reference images rather than RefGlitch ground-truth pairs.
4. **Total Live API Spend:** The complete `v1.2.0` `gemini-3.8-flash` sweep (`150 x 3` VideoGameQA + `84 x 3` GlitchBench = `702` live VLM inferences) cost **`$0.8811` USD** total.
