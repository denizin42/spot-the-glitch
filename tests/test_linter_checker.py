"""Tests for the pre-commit linter, static code checker, and semantic version consistency verifier."""

from pathlib import Path

from spot_the_glitch.utils.code_checker import (
    check_multi_agent_and_zenhub_hygiene,
    check_notebook_academic_integrity,
    check_python_ast_and_hygiene,
    check_semver_alignment,
    run_all_static_checks,
)


def test_semver_alignment_across_project_files():
    repo_root = Path(__file__).resolve().parent.parent
    errors = check_semver_alignment(repo_root)
    assert errors == [], f"Semantic version mismatch detected: {errors}"


def test_python_ast_and_hygiene_passes_on_codebase():
    repo_root = Path(__file__).resolve().parent.parent
    errors = check_python_ast_and_hygiene(repo_root)
    assert errors == [], f"Code hygiene or AST errors detected: {errors}"


def test_notebook_academic_integrity_guard():
    repo_root = Path(__file__).resolve().parent.parent
    errors = check_notebook_academic_integrity(repo_root)
    assert errors == [], f"Notebook academic integrity check failed: {errors}"


def test_multi_agent_and_zenhub_config_alignment():
    repo_root = Path(__file__).resolve().parent.parent
    errors = check_multi_agent_and_zenhub_hygiene(repo_root)
    assert errors == [], f"Multi-agent or ZenHub configuration check failed: {errors}"


def test_run_all_static_checks_passes():
    repo_root = Path(__file__).resolve().parent.parent
    passed, report_lines = run_all_static_checks(repo_root)
    assert passed, "Static checks failed:\n" + "\n".join(report_lines)
