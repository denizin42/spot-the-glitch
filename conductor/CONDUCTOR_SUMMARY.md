# Conductor Track Summary (`v1.3.0`)

> **Project:** Spot the Glitch — Can Vision-Language Models Replace Manual Visual QA in Games?  
> **Target Conference:** ICSE 2027 UISE Workshop  
> **Course & Team:** CS 440 Group 2 — David Jablonski (`@denizin42`), James Richardson (`@RichardsonJC`), Chris Mills (`@chris-mills03`)  
> **Status:** Tracks 1 & 2 Complete (`v1.3.0`, Issues `#1`–`#7`, `#29`–`#30` Closed, 123/123 tests passing, 9/9 mutants killed, 38 MLflow runs + 13 GenAI traces); Track 3 Active for Final Human-Authored Report, Video & Canvas Submission (Nov 28, 2026 1:59 AM MST)

---

## 1. Conductor Track Structure

| Track | Status | Focus | Plan |
| :--- | :---: | :--- | :--- |
| `uise2027_benchmark_and_report_20261025` | Complete | Core modules, CLIP baseline, VLM providers, FSM Oracle, mutation harness (`#1`–`#7`) | [`plan.md`](./tracks/uise2027_benchmark_and_report_20261025/plan.md) |
| `live_experiments_and_v1_release_20261126` | Complete | DataFrame notebook outputs, CLIP caching/batching, MLflow tracking, live `v1.1.0` (`gemini-2.5-flash-lite`) & `v1.2.0` (`gemini-3.8-flash`) runs & releases (`#29`, `#30`) | [`plan.md`](./tracks/live_experiments_and_v1_release_20261126/plan.md) |
| `final_submission_and_report_20261126` | In Progress | Issue `#8` 100% human-authored 4+ page IEEEtran PDF, `#31` ≤ 3-min walkthrough video, `#32` `group_2.zip` + Canvas upload + Teams peer eval | [`plan.md`](./tracks/final_submission_and_report_20261126/plan.md) |

---

## 2. Program Progress Flow

```mermaid
flowchart LR
    T1["Track 1: Core Harness, FSM & Tests (#1-#7 Done)"] --> T2["Track 2: Live Runs, Tuning, MLflow & v1.3.0 (#29-#30 Done)"]
    T2 --> T3["Track 3: 100% Human IEEE Report (#8), Video (#31) & group_2.zip (#32)"]
```

---

## 3. Remaining Deliverables Before Nov 28, 2026 (1:59 AM MST)

| Deliverable | Issue | Owner / Policy | Verification |
| :--- | :---: | :--- | :--- |
| 4+ page IEEE two-column (`IEEEtran`) PDF report + notebook narrative blocks | `#8` | **100% Human-Authored (NO AI)** — David, James, Chris | `check_notebook_academic_integrity` + `reports/paper/main.tex` PDF compile (`v1.3.0` figures & LaTeX table) |
| ≤ 3-minute code walkthrough video | `#31` | David, James, Chris | Video length ≤ 3:00, clear audio/screen capture |
| Clean `group_2.zip`, Canvas upload & Teams peer evaluations | `#32` | David, James, Chris | Zero secrets/raw data/checkpoints/DBs in zip; Canvas upload before `2026-11-28 01:59 AM MST` |
