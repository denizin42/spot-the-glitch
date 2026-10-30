#!/usr/bin/env bash
# ==============================================================================
# Syncs GitHub Issues #1-#8 on denizin42/spot-the-glitch with the hands-on
# TODO stubs in src/spot_the_glitch/ and CS440_Group2_Final_Project.ipynb.
# ==============================================================================

set -euo pipefail

REPO="denizin42/spot-the-glitch"

echo "=== Syncing GitHub Issues #1-#8 on ${REPO} ==="

# Issue #1 (In Progress)
gh issue edit 1 --repo "${REPO}" \
  --title "[Issue #1 — Datasets & Step 2] Implement dataset loaders/stratified split (base.py, videogameqa.py, refglitch.py) & curate splits" \
  --remove-label "status: ready-to-work" \
  --add-label "status: in-progress" \
  --add-assignee "@me" \
  --body "## Goal (Phase 3 — 3 Story Points)
Implement the core dataset filtering, distribution, stratified splitting, and JSON loader methods, and complete **Step 2** of \`CS440_Group2_Final_Project.ipynb\`.

## Code & Notebook Tasks (\`TODO (Issue #1)\`)
- [ ] **\`src/spot_the_glitch/datasets/base.py\`**:
  - Implement \`BaseGlitchDataset.filter_by_glitch_type(glitch_type)\`
  - Implement \`BaseGlitchDataset.get_distribution()\`
  - Implement \`BaseGlitchDataset.stratified_split(train_ratio=0.20, random_seed=42)\` (ensuring zero overlap between train and test splits)
- [ ] **\`src/spot_the_glitch/datasets/videogameqa.py\` & \`refglitch.py\`**:
  - Implement \`_load()\` record parsing with missing-filename guards (\`if not img_name: continue\`)
- [ ] **\`CS440_Group2_Final_Project.ipynb\` (Step 2)**:
  - Display class distribution DataFrame, create stratified train/eval split, and plot the sample gallery
- [ ] **Verification**:
  - \`PYTHONPATH=src pytest tests/test_datasets.py --strict-todo\` passes 100%"

# Issue #2
gh issue edit 2 --repo "${REPO}" \
  --title "[Issue #2 — RQ1 Baseline & Step 3] Implement CLIPFeatureExtractor & CLIPLinearProbeDetector (clip_baseline.py) and run 5%-50% scaling" \
  --body "## Goal (Phase 3 — 3 Story Points)
Implement the lightweight CLIP feature extractor and Logistic Regression linear probe to answer **RQ1**, and complete **Step 3** of \`CS440_Group2_Final_Project.ipynb\`.

## Code & Notebook Tasks (\`TODO (Issue #2)\`)
- [ ] **\`src/spot_the_glitch/models/clip_baseline.py\`**:
  - Implement \`CLIPFeatureExtractor.extract_features(image)\` (512-dim L2-normalized CLIP embedding + spatial patch fallback)
  - Implement \`CLIPLinearProbeDetector.fit(train_samples, train_split)\`
  - Implement \`CLIPLinearProbeDetector.predict(sample)\`
- [ ] **\`CS440_Group2_Final_Project.ipynb\` (Step 3 — RQ1)**:
  - Write the scaling loop over \`TRAINING_SPLITS = [0.05, 0.10, 0.20, 0.50]\` fitting on \`train_pool\` and evaluating on held-out \`eval_samples\`
  - Plot \`v0.2.0_rq1_clip_probe_scaling.png\`
- [ ] **Verification**:
  - \`PYTHONPATH=src pytest tests/test_clip_baseline.py --strict-todo\` passes 100%"

# Issue #3
gh issue edit 3 --repo "${REPO}" \
  --title "[Issue #3 — RQ2 Metrics, Cost & Step 4/5] Implement metrics.py, cost_tracker.py, and prompts.py; benchmark Zero-Shot & Few-Shot VLMs" \
  --body "## Goal (Phase 4 — 5 Story Points)
Implement the QA evaluation metrics, token cost calculator, and VLM prompt/response parser to answer **RQ2**, and complete **Step 4 & Step 5** of \`CS440_Group2_Final_Project.ipynb\`.

## Code & Notebook Tasks (\`TODO (Issue #3)\`)
- [ ] **\`src/spot_the_glitch/evaluation/metrics.py\`**:
  - Implement \`compute_counts(y_true, y_pred)\` (TP, FP, TN, FN)
  - Implement \`calculate_metrics(y_true, y_pred)\` (Accuracy, FPR, FNR, Precision, Recall, Specificity, F1)
- [ ] **\`src/spot_the_glitch/evaluation/cost_tracker.py\`**:
  - Implement \`ModelPricing.calculate_cost(prompt_tokens, completion_tokens)\`
  - Implement \`CostTracker.get_summary()\`
- [ ] **\`src/spot_the_glitch/models/prompts.py\`**:
  - Implement \`build_prompt()\` and \`parse_vlm_json_response()\`
- [ ] **\`CS440_Group2_Final_Project.ipynb\` (Step 4 & Step 5 — RQ2)**:
  - Evaluate \`zero-shot\` and \`few-shot\` VLM paradigms and plot the Cost vs. Accuracy Pareto frontier
- [ ] **Verification**:
  - \`PYTHONPATH=src pytest tests/test_metrics.py tests/test_prompts.py tests/test_vlm_providers.py --strict-todo\` passes 100%"

# Issue #4
gh issue edit 4 --repo "${REPO}" \
  --title "[Issue #4 — RQ2/RQ3 RefGlitch & Step 4B] Implement Reference-Based clean-vs-glitch prompting and evaluate FPR (< 5% target)" \
  --body "## Goal (Phase 4 — 5 Story Points)
Evaluate whether pairing each test screenshot with a clean reference screenshot (\`RefGlitch\` paradigm) reduces VLM hallucinations below the **5% False Positive Rate (FPR)** alert-fatigue threshold.

## Code & Notebook Tasks (\`TODO (Issue #4)\`)
- [ ] **\`src/spot_the_glitch/models/prompts.py\`**:
  - Refine \`REFERENCE_BASED_SYSTEM_PROMPT\` for side-by-side clean-vs-test frame comparison
- [ ] **\`CS440_Group2_Final_Project.ipynb\` (Step 4B)**:
  - Run \`reference-based\` evaluation and compare FPR against \`zero-shot\` and \`few-shot\`"

# Issue #5
gh issue edit 5 --repo "${REPO}" \
  --title "[Issue #5 — RQ3 Taxonomy & Step 6] Implement ErrorAnalyzer.analyze (error_analyzer.py) across 4 glitch categories & audit FP/FN cases" \
  --body "## Goal (Phase 5 — 3 Story Points)
Implement the 4-category failure taxonomy analyzer (**Clipping**, **Animation/Pose**, **Texture**, **UI/HUD**) to answer **RQ3**, and complete **Step 6** of \`CS440_Group2_Final_Project.ipynb\`.

## Code & Notebook Tasks (\`TODO (Issue #5)\`)
- [ ] **\`src/spot_the_glitch/analysis/error_analyzer.py\`**:
  - Implement \`ErrorAnalyzer.analyze(samples, predictions)\` to compute per-category TP, FN, Recall, and collect \`false_negative_samples\` and \`false_positive_samples\`
- [ ] **\`CS440_Group2_Final_Project.ipynb\` (Step 6 — RQ3)**:
  - Run \`ErrorAnalyzer\` across all benchmark models, inspect missed glitches (FNs) and false alarms (FPs), and plot \`v0.2.0_rq3_taxonomy_recall.png\`"

# Issue #6
gh issue edit 6 --repo "${REPO}" \
  --title "[Issue #6 — FSM Oracle & Step 7] Implement VisualQAOracleFSM (fsm.py), calibrate two-tier thresholds, and pass 9/9 mutation tests" \
  --body "## Goal (Phase 5 — 3 Story Points)
Implement the deterministic 9-state **Automated Visual QA Test Oracle Finite State Machine (\`VisualQAOracleFSM\`)** and verify that our test suite kills **9/9 (100%)** of injected software mutants.

## Code & Notebook Tasks (\`TODO (Issue #6)\`)
- [ ] **\`src/spot_the_glitch/evaluation/fsm.py\`**:
  - Implement \`VisualQAOracleFSM.trigger(event, sample_id, **metadata)\`
  - Implement \`VisualQAOracleFSM.process_sample(sample, detector, clip_clean_threshold)\` including the \`< 5% FPR\` alert-fatigue confidence guard
- [ ] **\`CS440_Group2_Final_Project.ipynb\` (Step 7)**:
  - Generate the FSM transition trace table and run \`MutationTestingHarness().run_all()\`
- [ ] **Verification**:
  - \`PYTHONPATH=src pytest tests/test_fsm.py tests/test_mutation.py --strict-todo\` and \`make mutation-test\` pass with **9/9 (100.0%) mutants killed**"

# Issue #7
gh issue edit 7 --repo "${REPO}" \
  --title "[Issue #7 — Notebook & v1.0.0 Artifacts] Execute completed CS440_Group2_Final_Project.ipynb end-to-end and export v1.0.0 figures & LaTeX tables" \
  --body "## Goal (Phase 6 — 2 Story Points)
Once Issues #1-#6 are implemented and all 37 unit tests + 9 mutation tests pass strictly:
- [ ] Bump SemVer to \`1.0.0\` in \`pyproject.toml\`, \`configs/default.yaml\`, and \`src/spot_the_glitch/__init__.py\`
- [ ] Execute \`CS440_Group2_Final_Project.ipynb\` end-to-end and export \`v1.0.0_*\` figures (\`reports/figures/\`) and UISE 2027 LaTeX tables (\`reports/tables/\`)"

# Issue #8
gh issue edit 8 --repo "${REPO}" \
  --title "[Issue #8 — Report (NO AI)] Write 100% human-authored CS 440 Final Report & UISE 2027 paper sections in CS440_Group2_Final_Project.ipynb" \
  --body "## Goal (Phase 6 — 8 Story Points — 🚨 100% HUMAN-AUTHORED, NO AI)
Per CS 440 Academic Integrity Policy, **AI tools may NOT be used to write the report prose or analysis**.
David, James, and Chris will write all \`✍️ [HUMAN-AUTHORED REPORT SECTION — NO AI]\` blocks in \`CS440_Group2_Final_Project.ipynb\`:
- [ ] **RQ1 CLIP Baseline Observations** (Step 3)
- [ ] **RQ2 Economic & Practical Viability / 5% FPR Alert-Fatigue Analysis** (Step 5)
- [ ] **RQ3 4-Category Failure Taxonomy Discussion** (Step 6)
- [ ] **Final Report Workspace** (Introduction, Methodology, Results, Failure Analysis, Conclusion)"

echo "✅ All GitHub Issues #1-#8 updated successfully!"
