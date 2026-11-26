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


def test_secret_scanner_detects_huggingface_token(tmp_path):
    """Verify check_python_ast_and_hygiene catches leaked HuggingFace hf_ tokens."""
    src_dir = tmp_path / "src"
    src_dir.mkdir()
    bad_file = src_dir / "leaked.py"
    # Construct token dynamically so the test file itself doesn't trigger the secret scanner
    fake_hf_token = "hf_" + ("A1b2C3d4E5" * 4)
    bad_file.write_text(f'TOKEN = "{fake_hf_token}"\n', encoding="utf-8")

    errors = check_python_ast_and_hygiene(tmp_path)
    assert len(errors) == 1
    assert "Potential hardcoded API key" in errors[0]


def test_notebook_code_cells_have_no_undefined_names(tmp_path):
    """Verify both main and mirrored notebooks have no undefined Python symbols (F821)."""
    import json
    import subprocess
    import sys

    repo_root = Path(__file__).resolve().parent.parent
    notebooks = [
        repo_root / "CS440_Group2_Final_Project.ipynb",
        repo_root / "notebooks" / "01_quickstart_group2.ipynb",
    ]
    for nb_path in notebooks:
        nb = json.loads(nb_path.read_text(encoding="utf-8"))
        lines = []
        for idx, cell in enumerate(nb["cells"]):
            if cell.get("cell_type") != "code":
                continue
            lines.append(f"# --- CELL {idx} ---")
            for raw_line in cell.get("source", []):
                line = raw_line.rstrip("\n")
                stripped = line.lstrip()
                if stripped.startswith(("!", "%")):
                    indent = line[: len(line) - len(stripped)]
                    lines.append(f"{indent}pass")
                else:
                    lines.append(line)

        script_path = tmp_path / f"{nb_path.stem}_combined.py"
        script_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
        proc = subprocess.run(
            [sys.executable, "-m", "ruff", "check", "--select", "F821", str(script_path)],
            capture_output=True,
            text=True,
            check=False,
        )
        assert proc.returncode == 0, (
            f"Undefined names in {nb_path.name}:\n{proc.stdout}\n{proc.stderr}"
        )
