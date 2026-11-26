# Implementation Plan: `live_experiments_and_v1_release_20261126`

> **Legend:** `[x]` Completed | `[~]` In Progress | `[ ]` To Do

---

## Phase 1: Notebook DataFrame Output Standardization

- [x] Add `print_summary: bool = True` option to `BenchmarkEvaluator.evaluate()` so notebook runs keep `tqdm` progress bars while suppressing ASCII console dumps.
- [x] Refactor Steps 1, 2, 3, 4A, 4B, 6, 7, 7B, and 7C in `CS440_Group2_Final_Project.ipynb` to render all summaries, counts, metrics, FSM traces, mutation results, and export logs as `pandas.DataFrame` tables.
- [x] Synchronize `notebooks/01_quickstart_group2.ipynb` mirror with `CS440_Group2_Final_Project.ipynb`.

---

## Phase 2: Final Live Multi-Dataset Benchmark Execution

- [x] Execute fresh `v1.1.0` live `gemini-2.5-flash-lite` on `VideoGameQA-Bench` (`150 × 3` paradigms: `zero-shot` 67.3% Acc, `few-shot` 52.7% Acc / 1.4% FPR, `reference-based` 61.3% Acc).
- [x] Execute Step 6 live `gemini-2.5-flash-lite` on balanced `GlitchBench` RQ3 slice (`21 × 4 = 84` images × 3 paradigms, `run_tag="glitchbench"`, 36–42s/run; total credit spend `$0.0842`).
- [ ] *(Optional — gated external dependency)* If HuggingFace approves `asgaardlab/RefGlitch`, add `HF_TOKEN` to `.env`, download & filter `refglitch`, and run Step 7C paired evaluation.
- [x] Execute Step 7B to export final `reports/figures/v1.1.0_*.png` and `reports/tables/v1.1.0_uise_benchmark_table.tex` and visually inspect every PNG and LaTeX row.

---

## Phase 3: PR Merge & SemVer `v1.1.0` Release

- [x] Verify `python3 scripts/lint_and_check.py`, `PYTHONPATH=src pytest tests/` (90/90 passing), and `make mutation-test` (9/9 killed).
- [x] Merge PR #28 (`feat/vlm-hardening-docs-dataframes` → `main`) after GitHub Actions CI passes (Python 3.10 & 3.11 green).
- [x] Cut annotated SemVer tag (`git tag -a v1.1.0 -m "Release v1.1.0"`) on `main`, push tag to origin, and publish GitHub Release `v1.1.0`.
