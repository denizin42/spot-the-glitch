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

## 1. Team Roles & Hands-On Work Breakdown Structure (Issues `#1`–`#8`)

To ensure every teammate gains deep hands-on knowledge of the codebase before writing the report, the core modules in `src/spot_the_glitch/` and experimental cells in [`CS440_Group2_Final_Project.ipynb`](CS440_Group2_Final_Project.ipynb) are organized into `TODO (Issue #1–#6)` exercises:

| Track / Role | GitHub Issues | Core `TODO` Files & Notebook Steps | Verification Command |
| :--- | :--- | :--- | :--- |
| **Track A: Datasets & CLIP Baseline Lead (RQ1)** | **Issues #1 & #2** | `datasets/base.py` (`filter_by_glitch_type`, `get_distribution`, `stratified_split`), `videogameqa.py`, `refglitch.py`, `models/clip_baseline.py` (`extract_features`, `fit`, `predict`) + **Notebook Steps 2 & 3** | `PYTHONPATH=src pytest tests/test_datasets.py tests/test_clip_baseline.py --strict-todo` |
| **Track B: Metrics, Cost & VLM Prompting Lead (RQ2)** | **Issues #3 & #4** | `evaluation/metrics.py` (`compute_counts`, `calculate_metrics`), `cost_tracker.py` (`calculate_cost`, `get_summary`), `models/prompts.py` (`build_prompt`, `parse_vlm_json_response`) + **Notebook Steps 4 & 5** | `PYTHONPATH=src pytest tests/test_metrics.py tests/test_prompts.py tests/test_vlm_providers.py --strict-todo` |
| **Track C: Taxonomy & FSM Oracle Lead (RQ3)** | **Issues #5 & #6** | `analysis/error_analyzer.py` (`ErrorAnalyzer.analyze`), `evaluation/fsm.py` (`VisualQAOracleFSM.trigger`, `process_sample`) + **Notebook Steps 6 & 7** | `PYTHONPATH=src pytest tests/test_evaluator.py tests/test_fsm.py tests/test_mutation.py --strict-todo && make mutation-test` |
| **All Teammates: v1.0.0 Export & Human Report** | **Issues #7 & #8** | Execute completed `CS440_Group2_Final_Project.ipynb` end-to-end (`v1.0.0` figures & LaTeX table) and write all `✍️ [HUMAN-AUTHORED REPORT SECTION — NO AI]` sections in your own words. | `make lint && PYTHONPATH=src pytest tests/ --strict-todo` |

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
