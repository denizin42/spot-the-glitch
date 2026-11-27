# Implementation Plan: `final_submission_and_report_20261126`

> **Legend:** `[x]` Completed | `[~]` In Progress | `[ ]` To Do  
> **Deadline:** Saturday, November 28, 2026 at 1:59 AM MST

---

## Phase 1: 100% Human-Authored Final Report (Issue #8 — NO AI)

- [ ] Complete human-authored RQ1, RQ2, and RQ3 observation blocks in `CS440_Group2_Final_Project.ipynb` (David, James, Chris).
- [ ] Draft 4+ page IEEE two-column (`IEEEtran`) manuscript sections (Abstract, Introduction, Methodology, Experiments, Error Analysis, Threats to Validity, Conclusion) 100% human-authored.
- [ ] Embed `reports/figures/v1.3.0_*.png` (and/or `v1.2.0`/`v1.1.0` figures) and `reports/tables/v1.3.0_uise_benchmark_table.tex` into `reports/paper/main.tex` and compile the final PDF.
- [ ] Proofread figures, table numbers, citations, and formatting against the CS 440 rubric.

---

## Phase 2: Walkthrough Video & Presentation (≤ 3 Minutes)

- [ ] Outline talking points split across Group 2 (architecture & datasets, CLIP vs. Gemini RQ1/RQ2 results, GlitchBench RQ3 taxonomy & FSM/mutation verification).
- [ ] Record ≤ 3-minute screen-share walkthrough using `CS440_Group2_Final_Project.ipynb` DataFrame outputs and `docs/` Mermaid diagrams.
- [ ] Verify video length (≤ 3:00), audio clarity, and playback format.

---

## Phase 3: Packaging & Canvas Submission (`group_2.zip`)

- [x] Verify `README.md` prominently links to `https://github.com/denizin42/spot-the-glitch` and `requirements.txt` lists all runtime dependencies (including `mlflow` & `ipykernel`).
- [ ] Package `group_2.zip` (explicitly excluding `.env`, `data/raw/`, `data/processed/`, `data/cache/`, `outputs/.ckpt_*.jsonl`, `mlruns/`, `*.db`, and `.git/`).
- [ ] Upload `group_2.zip`, final IEEE PDF report, and walkthrough video to Canvas before `2026-11-28 01:59 AM MST`.
- [ ] Submit individual Teams peer evaluations for all Group 2 members and close GitHub Issue #8.
