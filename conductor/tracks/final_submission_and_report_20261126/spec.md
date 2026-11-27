# Track Specification: `final_submission_and_report_20261126`

## 1. Objective

Complete and submit all required CS 440 Group 2 Final Project deliverables on Canvas by **Saturday, November 28, 2026 at 1:59 AM MST** (400 points) while strictly honoring CS 440's **100% Human-Authored Report (NO AI)** academic integrity rule.

> **CS 440 Academic Integrity Policy (Mandatory):** AI coding assistants may **NOT** draft, rewrite, or generate any prose for the final report or notebook narrative cells. All written analysis in Issue #8 and the IEEEtran PDF must be authored exclusively by David Jablonski, James Richardson, and Chris Mills.

## 2. Required Canvas Deliverables

1. **4+ Page IEEE Two-Column Report (`IEEEtran` PDF — 100% Human-Authored):**
   - Covers Introduction, Related Work, Methodology (CLIP/SigLIP baseline, 3-step zero-leakage tuning, VLM prompting paradigms, two-tier `VisualQAOracleFSM`, mutation testing), Experimental Results (RQ1, RQ2, RQ3 using exported `v1.3.0_*.png` figures and `v1.3.0_uise_benchmark_table.tex` wired into `reports/paper/main.tex`), Failure Case Studies, Threats to Validity, and Conclusion.
   - Complete matching `✍️ [HUMAN-AUTHORED REPORT SECTION — NO AI]` blocks in `CS440_Group2_Final_Project.ipynb`.
2. **Code Walkthrough Video / Presentation (≤ 3 minutes):**
   - Concise team walkthrough demonstrating repository architecture (`docs/`), live notebook DataFrame outputs, RQ1/RQ2/RQ3 charts, MLflow tracking UI, FSM triage traces, and 100% mutation score.
3. **Code Archive (`group_2.zip`):**
   - Contains `README.md` (with clickable GitHub link to `denizin42/spot-the-glitch`), `requirements.txt`, `src/`, `scripts/`, `tests/`, `docs/`, `CS440_Group2_Final_Project.ipynb`, and `reports/` (`v1.3.0` figures, LaTeX tables, & `paper/main.tex`).
   - **Excludes:** `.env` (secrets!), `data/raw/`, `data/processed/`, `data/cache/`, `outputs/.ckpt_*.jsonl`, `mlruns/`, `*.db`, `__pycache__/`, `.git/`, and LaTeX temp files (`*.aux`, `*.log`, `*.fls`, `*.fdb_latexmk`, `*.synctex.gz`).
4. **Teams Peer Evaluation:**
   - Individual peer evaluation submitted on CSU Canvas / Teams by every Group 2 member.

## 3. Acceptance Criteria

- [ ] 4+ page `IEEEtran` two-column PDF compiles cleanly with all `v1.3.0` figures and escaped LaTeX benchmark table embedded (100% human-authored).
- [ ] ≤ 3-minute code walkthrough video recorded and verified for audio/visual clarity.
- [ ] `group_2.zip` verified clean (contains `README.md` + `requirements.txt`, zero secrets or raw multi-GB datasets).
- [ ] Canvas submission uploaded before `2026-11-28 01:59 AM MST` and all 3 teammates complete peer evaluations.
