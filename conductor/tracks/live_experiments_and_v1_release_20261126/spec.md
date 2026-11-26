# Track Specification: `live_experiments_and_v1_release_20261126`

## 1. Objective

Finalize all live experimental runs, standardize every interactive notebook output as structured `pandas.DataFrame` tables, regenerate clean `v1.0.0` publication figures and escaped LaTeX tables, merge PR #27 into `main`, and cut the annotated `v1.0.0` SemVer release tag.

## 2. Scope & Deliverables

1. **DataFrame-Only Notebook Reporting (`CS440_Group2_Final_Project.ipynb`):**
   - Every code cell from Step 1 through Step 7C renders structured outputs using `display(pd.DataFrame(...))` rather than raw text prints or ASCII tables (while keeping `tqdm` progress bars during live API inference via `print_summary=False`).
2. **Final Live Gemini Experiments (`gemini-2.5-flash-lite`, REST + 640px JPEG):**
   - **RQ1 & RQ2 (`VideoGameQA-Bench`):** 843-sample CLIP linear-probe scaling (`5%`, `10%`, `20%`, `50%`) plus aligned `150 × 3` live Gemini paradigm benchmark (`zero-shot`, `few-shot`, `reference-based`).
   - **RQ3 (`GlitchBench` 4-Category Taxonomy):** Balanced `21 × 4 = 84` live Gemini + CLIP-20% evaluation across `Clipping`, `Animation/Pose`, `Texture`, and `UI` with `run_tag="glitchbench"`.
   - **Optional `RefGlitch` Paired Check:** Execute Step 7C paired evaluation if HuggingFace approves gated access to `asgaardlab/RefGlitch` and `HF_TOKEN` is configured in `.env`.
3. **Versioned Artifact Verification (`v1.0.0`):**
   - Visually verify all five `reports/figures/v1.0.0_*.png` figures (no overlapping legends/labels, all 4 RQ3 categories populated) and verify `reports/tables/v1.0.0_uise_benchmark_table.tex` compiles cleanly in LaTeX (`\%`, `\_` escaped).
4. **Release Engineering:**
   - Merge PR #27 (`feat/multi-dataset-notebook` → `main`) with CI green (`lint_and_check.py` + `pytest` + `make mutation-test`).
   - Tag `git tag -a v1.0.0` on `main` and publish the GitHub release.

## 3. Acceptance Criteria

- [ ] All code cells in `CS440_Group2_Final_Project.ipynb` display outputs as `pandas.DataFrame` tables.
- [ ] Live `VideoGameQA-Bench` (`150 × 3`) and `GlitchBench` (`84 × 3`) checkpoints and `eval_v1.0.0_*.json` artifacts are complete.
- [ ] All 5 `reports/figures/v1.0.0_*.png` figures and `reports/tables/v1.0.0_uise_benchmark_table.tex` are exported and visually verified.
- [ ] `python3 scripts/lint_and_check.py` and `PYTHONPATH=src pytest tests/ --strict-todo` pass 100% locally and on GitHub Actions CI.
- [ ] PR #27 is merged to `main` and annotated tag `v1.0.0` is pushed.
