"""Tests verifying fresh-install packaging dependencies, setup script, and IEEE template."""

from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent


def test_requirements_include_fresh_install_runtime_dependencies() -> None:
    """Verify requirements.txt declares dataset download, SigLIP tokenizer, and notebook deps."""
    req_text = (REPO_ROOT / "requirements.txt").read_text(encoding="utf-8").lower()
    for pkg in ("huggingface_hub", "sentencepiece", "protobuf", "jupyterlab", "mlflow"):
        assert pkg in req_text, f"Missing required package {pkg!r} in requirements.txt"


def test_pyproject_has_no_broken_console_script_targets() -> None:
    """Verify pyproject.toml does not point [project.scripts] to nonexistent modules."""
    pyproject_text = (REPO_ROOT / "pyproject.toml").read_text(encoding="utf-8")
    assert "spot_the_glitch.scripts." not in pyproject_text
    for pkg in ("huggingface_hub", "sentencepiece", "protobuf", "jupyterlab"):
        assert pkg in pyproject_text.lower(), (
            f"Missing optional dependency {pkg!r} in pyproject.toml"
        )


def test_setup_script_installs_tracking_extra() -> None:
    """Verify scripts/setup.sh installs vlm, dev, and tracking extras together."""
    setup_text = (REPO_ROOT / "scripts" / "setup.sh").read_text(encoding="utf-8")
    assert 'pip install -e ".[vlm,dev,tracking]"' in setup_text


def test_ieee_paper_template_uses_icse_10pt_conference_class() -> None:
    """Verify reports/paper/main.tex conforms to ICSE 2027 10pt IEEEtran conference class."""
    tex_text = (REPO_ROOT / "reports" / "paper" / "main.tex").read_text(encoding="utf-8")
    assert r"\documentclass[10pt,conference]{IEEEtran}" in tex_text
    assert "compsoc" not in tex_text
