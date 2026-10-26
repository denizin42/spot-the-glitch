"""Pre-commit static code checker, AST verifier, SemVer alignment validator, and AI-report guard."""

import ast
import json
import re
from pathlib import Path
from typing import List, Tuple

import yaml

from spot_the_glitch import __version__


def check_semver_alignment(repo_root: Path) -> List[str]:
    """Verify that __version__, pyproject.toml, and configs/default.yaml share the same SemVer."""
    errors: List[str] = []
    pkg_version = __version__.strip()

    pyproject_path = repo_root / "pyproject.toml"
    if pyproject_path.exists():
        content = pyproject_path.read_text(encoding="utf-8")
        match = re.search(r'^version\s*=\s*"([^"]+)"', content, re.MULTILINE)
        if not match:
            errors.append("pyproject.toml is missing a top-level version field.")
        elif match.group(1) != pkg_version:
            errors.append(
                f"Version mismatch: pyproject.toml has '{match.group(1)}' but spot_the_glitch.__version__ is '{pkg_version}'."
            )

    config_path = repo_root / "configs" / "default.yaml"
    if config_path.exists():
        with open(config_path, "r", encoding="utf-8") as f:
            cfg = yaml.safe_load(f) or {}
        cfg_ver = str(cfg.get("project", {}).get("version", "")).strip()
        if cfg_ver != pkg_version:
            errors.append(
                f"Version mismatch: configs/default.yaml has '{cfg_ver}' but spot_the_glitch.__version__ is '{pkg_version}'."
            )

    return errors


def check_python_ast_and_hygiene(repo_root: Path) -> List[str]:
    """Parse all Python files in src/, tests/, and scripts/ to verify valid syntax and no leaked secrets."""
    errors: List[str] = []
    target_dirs = [repo_root / "src", repo_root / "tests", repo_root / "scripts"]
    secret_pattern = re.compile(r"(AIza[0-9A-Za-z\-_]{35}|sk-[A-Za-z0-9]{32,}|hf_[A-Za-z0-9]{30,})")

    for directory in target_dirs:
        if not directory.exists():
            continue
        for py_file in sorted(directory.rglob("*.py")):
            rel = py_file.relative_to(repo_root)
            source = py_file.read_text(encoding="utf-8")
            try:
                ast.parse(source, filename=str(rel))
            except SyntaxError as exc:
                errors.append(f"SyntaxError in {rel}:{exc.lineno}: {exc.msg}")

            if secret_pattern.search(source):
                errors.append(f"Potential hardcoded API key detected in {rel}.")

    return errors


def check_notebook_academic_integrity(repo_root: Path) -> List[str]:
    """Ensure the primary Jupyter Notebook preserves human-authored report markers and valid JSON."""
    errors: List[str] = []
    nb_path = repo_root / "CS440_Group2_Final_Project.ipynb"
    if not nb_path.exists():
        errors.append("Missing primary notebook: CS440_Group2_Final_Project.ipynb")
        return errors

    try:
        nb_data = json.loads(nb_path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        errors.append(f"Invalid JSON in CS440_Group2_Final_Project.ipynb: {exc}")
        return errors

    cells = nb_data.get("cells", [])
    human_sections = [
        c
        for c in cells
        if c.get("cell_type") == "markdown"
        and "HUMAN-AUTHORED REPORT SECTION" in "".join(c.get("source", []))
    ]
    if len(human_sections) < 4:
        errors.append(
            f"Expected at least 4 '[HUMAN-AUTHORED REPORT SECTION — NO AI]' cells in notebook, found {len(human_sections)}."
        )

    return errors


def check_multi_agent_and_zenhub_hygiene(repo_root: Path) -> List[str]:
    """Verify Claude Code, OpenAI Codex/Copilot, Gemini, and ZenHub config parity."""
    errors: List[str] = []
    required_files = [
        "CLAUDE.md",
        "AGENTS.md",
        "GEMINI.md",
        ".claude/settings.json",
        ".codex/config.yaml",
        ".github/copilot-instructions.md",
        ".github/ISSUE_TEMPLATE/zenhub_task.md",
        "docs/AI_AND_ZENHUB_GUIDE.md",
    ]
    for rel_path in required_files:
        if not (repo_root / rel_path).exists():
            errors.append(f"Missing multi-agent or ZenHub configuration file: {rel_path}")

    for agent_doc in ["CLAUDE.md", "AGENTS.md", "GEMINI.md"]:
        doc_path = repo_root / agent_doc
        if doc_path.exists():
            text = doc_path.read_text(encoding="utf-8")
            if "HUMAN-AUTHORED REPORT SECTION" not in text:
                errors.append(
                    f"{agent_doc} must enforce the CS 440 Academic Integrity marker ('HUMAN-AUTHORED REPORT SECTION')."
                )
            if "ZenHub" not in text:
                errors.append(f"{agent_doc} must document the ZenHub issue/pipeline workflow.")

    return errors


def run_all_static_checks(repo_root: Path) -> Tuple[bool, List[str]]:
    """Run all static checks and return (passed, summary_lines)."""
    report_lines: List[str] = []
    all_errors: List[str] = []

    semver_errs = check_semver_alignment(repo_root)
    all_errors.extend(semver_errs)
    report_lines.append(
        f"[{'PASS' if not semver_errs else 'FAIL'}] Semantic Versioning Alignment (v{__version__})"
    )

    ast_errs = check_python_ast_and_hygiene(repo_root)
    all_errors.extend(ast_errs)
    report_lines.append(
        f"[{'PASS' if not ast_errs else 'FAIL'}] Python AST Syntax & Secret Hygiene Check"
    )

    nb_errs = check_notebook_academic_integrity(repo_root)
    all_errors.extend(nb_errs)
    report_lines.append(
        f"[{'PASS' if not nb_errs else 'FAIL'}] Jupyter Notebook Academic Integrity Guard"
    )

    agent_errs = check_multi_agent_and_zenhub_hygiene(repo_root)
    all_errors.extend(agent_errs)
    report_lines.append(
        f"[{'PASS' if not agent_errs else 'FAIL'}] Multi-Agent (Claude/OpenAI/Gemini) & ZenHub Hygiene Check"
    )

    for err in all_errors:
        report_lines.append(f"  -> ERROR: {err}")

    return len(all_errors) == 0, report_lines
