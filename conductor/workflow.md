# Development Workflow & Quality Gates

## 1. Test-Driven Development (TDD)
All features and bug fixes follow strict TDD:
1. Write a failing unit, FSM, or mutation test in `tests/` first.
2. Implement the minimal clean code in `src/spot_the_glitch/` using clean top-level imports.
3. Verify all tests pass (`make test` and `make mutation-test`) and code checks pass (`make lint`).

## 2. Pre-Commit Linter & Static Code Checker
Every commit runs `.githooks/pre-commit` (`scripts/lint_and_check.py`), verifying:
- **SemVer Alignment:** `pyproject.toml`, `configs/default.yaml`, and `spot_the_glitch.__version__` must match.
- **AST & Secret Hygiene:** Valid Python syntax and zero hardcoded API keys.
- **Notebook Academic Integrity Guard:** At least 4 `✍️ [HUMAN-AUTHORED REPORT SECTION — NO AI]` blocks preserved in `CS440_Group2_Final_Project.ipynb`.
- **Ruff Linter & Test Suite:** `ruff check src/ tests/ scripts/` + `pytest tests/`.

## 3. Semantic Versioning & Changelog Discipline
- All generated artifacts in `outputs/`, `reports/figures/`, and `reports/tables/` are prefixed with the active semantic version (`v0.2.0`).
- Every notable change is recorded in [`CHANGELOG.md`](../CHANGELOG.md) following **[Keep a Changelog](https://keepachangelog.com/en/1.1.0/)**.
