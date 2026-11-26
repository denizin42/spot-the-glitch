# Conductor Track Summary (`v1.0.0`)

> **Project:** Spot the Glitch — Can Vision-Language Models Replace Manual Visual QA in Games?  
> **Target Conference:** ICSE 2027 UISE Workshop  
> **Course & Team:** CS 440 Group 2 — David Jablonski (`@denizin42`), James Richardson (`@RichardsonJC`), Chris Mills (`@chris-mills03`)  
> **Status:** Track 1 Complete (`v1.0.0`, Issues `#1`–`#7` Closed, 85/85 tests passing); Tracks 2 & 3 Active for Final Live Runs, Release Tagging, and Canvas Submission (Nov 28, 2026 1:59 AM)

---

## 1. Conductor Track Structure

| Track | Status | Focus | Plan |
| :--- | :---: | :--- | :--- |
| `uise2027_benchmark_and_report_20261025` | Complete | Core modules, CLIP baseline, VLM providers, FSM Oracle, mutation harness, `v1.0.0` bump (`#1`–`#7`) | [`plan.md`](./tracks/uise2027_benchmark_and_report_20261025/plan.md) |
| `live_experiments_and_v1_release_20261126` | In Progress | DataFrame notebook outputs, live GlitchBench 4-category RQ3 run, PR #27 merge & `v1.0.0` tag | [`plan.md`](./tracks/live_experiments_and_v1_release_20261126/plan.md) |
| `final_submission_and_report_20261126` | Open | Issue `#8` 100% human-authored 4+ page IEEEtran PDF, ≤3-min walkthrough video, `group_2.zip`, Teams peer eval | [`plan.md`](./tracks/final_submission_and_report_20261126/plan.md) |

---

## 2. Program Progress Flow

```mermaid
flowchart LR
    T1["Track 1: Core Harness, FSM & v1.0.0 (#1-#7 Done)"] --> T2["Track 2: DataFrame Outputs, Live GlitchBench RQ3 & Tag v1.0.0"]
    T2 --> T3["Track 3: 100% Human IEEE Report (#8), Video & group_2.zip"]
```

---

## 3. Remaining Deliverables Before Nov 28, 2026 (1:59 AM MST)

| Deliverable | Track | Owner / Policy | Verification |
| :--- | :--- | :--- | :--- |
| DataFrame-standardized notebook & GlitchBench RQ3 live run (`84 × 3`) | Track 2 | Group 2 + AI engineering support | `eval_v1.0.0_glitchbench_*.json` + 5 `v1.0.0_*.png` figures |
| Merge PR `#27` & push `v1.0.0` SemVer tag | Track 2 | David (`@denizin42`) | CI green (`85+` tests, `lint_and_check.py`, 9/9 mutants) |
| 4+ page IEEE two-column (`IEEEtran`) PDF report + notebook narrative blocks | Track 3 | **100% Human-Authored (NO AI)** — David, James, Chris | `check_notebook_academic_integrity` + PDF compile check |
| ≤ 3-minute code walkthrough video & `group_2.zip` + Teams peer eval | Track 3 | David, James, Chris | Canvas upload prior to `2026-11-28 01:59 AM` |
