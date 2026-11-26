# Implementation Plan: `live_experiments_and_v1_release_20261126`

> **Legend:** `[x]` Completed | `[~]` In Progress | `[ ]` To Do

---

## Phase 1: Notebook DataFrame Output Standardization

- [x] Add `print_summary: bool = True` option to `BenchmarkEvaluator.evaluate()` so notebook runs keep `tqdm` progress bars while suppressing ASCII console dumps.
- [x] Refactor Steps 1, 2, 3, 4A, 4B, 6, 7, 7B, and 7C in `CS440_Group2_Final_Project.ipynb` to render all summaries, counts, metrics, FSM traces, mutation results, and export logs as `pandas.DataFrame` tables.
- [x] Synchronize `notebooks/01_quickstart_group2.ipynb` mirror with `CS440_Group2_Final_Project.ipynb`.

---

## Phase 2: Final Live Multi-Dataset Benchmark Execution

- [x] Execute live `gemini-2.5-flash-lite` on `VideoGameQA-Bench` (`150 × 3` paradigms, `zero-shot`, `few-shot`, `reference-based`).
- [ ] Execute Step 6 live `gemini-2.5-flash-lite` on balanced `GlitchBench` RQ3 slice (`21 × 4 = 84` images × 3 paradigms, `run_tag="glitchbench"`).
- [ ] *(Optional — gated)* If HuggingFace approves `asgaardlab/RefGlitch`, add `HF_TOKEN` to `.env`, download & filter `refglitch`, and run Step 7C paired evaluation.
- [ ] Execute Step 7B to export final `reports/figures/v1.0.0_*.png` and `reports/tables/v1.0.0_uise_benchmark_table.tex` and visually inspect every PNG and LaTeX row.

---

## Phase 3: PR Merge & SemVer `v1.0.0` Release

- [ ] Verify `python3 scripts/lint_and_check.py`, `PYTHONPATH=src pytest tests/ --strict-todo`, and `make mutation-test` (9/9 killed).
- [ ] Merge PR #27 (`feat/multi-dataset-notebook` → `main`) after GitHub Actions CI passes.
- [ ] Cut annotated SemVer tag (`git tag -a v1.0.0 -m "Release v1.0.0"`) on `main` and push tag to origin.
