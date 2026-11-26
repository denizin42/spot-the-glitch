# Group 2 Team Handbook & Contribution Guidelines

**Project:** “Spot the Glitch”: Can Vision-Language Models Replace Manual Visual QA in Games?  
**Target:** UISE 2027 (Undergraduate / UI / Software Engineering Track)  
**Course:** CS440 Artificial Intelligence

## Group 2 Team Members

- **David Jablonski** — [@denizin42](https://github.com/denizin42) (`david.jablonski@colostate.edu`)
- **James Richardson** — [@RichardsonJC](https://github.com/RichardsonJC) (`james.richardson@colostate.edu`)
- **Chris Mills** — [@chris-mills03](https://github.com/chris-mills03) (`143140115+chris-mills03@users.noreply.github.com`)

### ⚠️ CS 440 Academic Integrity & AI Policy

- **Permitted AI Use:** Writing Python code, dataset parsers, model evaluation harnesses, unit tests, and `matplotlib` plotting utilities in [`CS440_Group2_Final_Project.ipynb`](CS440_Group2_Final_Project.ipynb).
- **Prohibited AI Use (Report Writing):** Do **NOT** use AI to write any part of the project report, written findings, or discussion sections. All `✍️ [HUMAN-AUTHORED REPORT SECTION — NO AI]` blocks in the notebook and final report must be written exclusively by Group 2 team members.

---

## 1. Team Roles & Work Breakdown Structure (Current Status: `v1.2.0`)

All engineering modules (`Issues #1–#7`, `#29`, `#30`) are complete and verified on `main` (`112` passing tests, `92%` coverage, `9/9` mutants killed). Only **Track 3** deliverables (`#8`, `#31`, `#32`) remain open:

| Track / Role | GitHub Issues | Core Modules & Deliverables | Verification Command |
| :--- | :--- | :--- | :--- |
| **Track A: Datasets & CLIP Baseline (RQ1)** *(Done)* | **Issues #1 & #2** | `datasets/` (`base.py`, `filtering.py`, `videogameqa.py`, `glitchbench.py`, `refglitch.py`), `models/clip_baseline.py` + **Notebook Steps 2 & 3** | `PYTHONPATH=src pytest tests/test_datasets.py tests/test_clip_baseline.py` |
| **Track B: Metrics, Cost & VLM Benchmark (RQ2)** *(Done)* | **Issues #3, #4 & #29** | `evaluation/metrics.py`, `cost_tracker.py`, `evaluator.py`, `models/prompts.py`, `models/vlm_*.py` + **Notebook Steps 4 & 5** | `PYTHONPATH=src pytest tests/test_metrics.py tests/test_prompts.py tests/test_vlm_providers.py` |
| **Track C: Taxonomy, FSM Oracle & MLflow (RQ3)** *(Done)* | **Issues #5, #6, #7 & #30** | `analysis/error_analyzer.py`, `visualizer.py`, `evaluation/fsm.py`, `mutation_runner.py`, `mlflow_tracker.py`, `mlflow_tracing.py` + **Notebook Steps 6 & 7** | `PYTHONPATH=src pytest tests/test_error_analyzer.py tests/test_fsm.py tests/test_mutation.py tests/test_mlflow_tracing.py && make mutation-test` |
| **Track 3: Report, Video & Submission** *(Open)* | **Issues #8, #31 & #32** | 100% human-authored IEEEtran report + `✍️ [HUMAN-AUTHORED REPORT SECTION — NO AI]` notebook cells, <= 3-min walkthrough video, and clean `group_2.zip` | `make lint && make test && make mutation-test` |

---

## 2. Git Workflow & Branch Strategy

We follow a feature-branch and pull-request workflow:

1. **`main` is protected:** No direct commits to `main`. All changes must arrive via a Pull Request.
2. **Branch Naming Conventions:**
   - `feature/<short-desc>` (e.g., `feature/clip-probe-vitl14`, `feature/videogameqa-loader`, `feature/gemini-few-shot`)
   - `fix/<short-desc>` (e.g., `fix/fpr-calculation`, `fix/image-resizing`)
   - `docs/<short-desc>` (e.g., `docs/uise-paper-outline`)
   - `experiment/<short-desc>` (e.g., `experiment/refglitch-pairwise-eval`)
3. **Commit Messages:** Use imperative, concise statements (e.g., `feat(models): implement logistic regression linear probe for CLIP`, `fix(eval): correct FPR denominator`).

---

## 3. Pull Request Checklist

Before submitting a PR:
- [ ] Code is formatted with `make format` or follows PEP 8 standards.
- [ ] All unit tests pass (`make test`).
- [ ] Any new feature has corresponding tests in `tests/`.
- [ ] If running a new benchmark experiment, the config file and results JSON are linked in the PR description.
- [ ] At least one peer review approval from a Group 2 teammate.

---

## 4. Experiment Reproducibility Standards

Whenever logging an evaluation run for the UISE 2027 paper:
- Fix the random seed (`--seed 42` by default).
- Never commit raw API keys or personal access tokens (`.env` is gitignored; use `.env.example`).
- Save experiment runs into `outputs/` using structured JSON containing:
  - Model name & parameters
  - Dataset split & sample count
  - Metric dictionary (`accuracy`, `fpr`, `fnr`, `precision`, `recall`, `f1`, `cost_per_image_usd`)
  - Per-glitch-category confusion counts
