---
name: ZenHub Task / Story (Group 2)
about: Create a task tracked on the ZenHub Board and Conductor Track (compatible with Claude Code, OpenAI Codex, and Gemini)
title: "[RQ1/RQ2/RQ3] Short descriptive title"
labels: ["enhancement"]
assignees: []
---

## 📋 ZenHub Board Metadata
* **ZenHub Pipeline:** `New Issues` / `Backlog` / `In Progress` / `Review/QA` / `Done`
* **Story Point Estimate:** `1` / `2` / `3` / `5` / `8`
* **Research Question / Epic:** `RQ1 (CLIP Baseline)` | `RQ2 (VLM Paradigms)` | `RQ3 (Failure Taxonomy)` | `Oracle FSM & QA` | `Report (Human-Only)`
* **Conductor Track ID:** `uise2027_benchmark_and_report_20261025`
* **Preferred AI Assistant (Optional):** Any (`Claude Code` / `OpenAI Codex` / `Gemini` / `Human-Only`)

---

## 🎯 Objective & Context
Describe what needs to be implemented, evaluated, or analyzed and why it matters for the UISE 2027 benchmark.

---

## ✅ Acceptance Criteria
- [ ] Failing test written first in `tests/` (TDD)
- [ ] Implementation completed in `src/spot_the_glitch/` or `CS440_Group2_Final_Project.ipynb`
- [ ] `make lint && make test && make mutation-test` passes (`100%` mutation score)
- [ ] `CHANGELOG.md` and `conductor/tracks/uise2027_benchmark_and_report_20261025/plan.md` updated
- [ ] PR opened with `Closes #<issue-number>` or `Connects to #<issue-number>` to auto-transition ZenHub pipeline
