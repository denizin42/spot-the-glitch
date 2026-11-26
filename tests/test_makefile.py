"""Tests verifying Makefile targets, .PHONY declarations, help parity, and CLI flags."""

import re
import subprocess
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
MAKEFILE_PATH = REPO_ROOT / "Makefile"


def _parse_makefile():
    lines = MAKEFILE_PATH.read_text(encoding="utf-8").splitlines()
    phony: set[str] = set()
    targets: set[str] = set()
    help_targets: set[str] = set()

    for line in lines:
        if line.startswith(".PHONY:"):
            phony.update(line.split(":", 1)[1].split())
        elif re.match(r"^[a-zA-Z0-9_-]+:", line):
            targets.add(line.split(":", 1)[0])
        m = re.search(r"make ([a-zA-Z0-9_-]+)", line)
        if line.startswith("\t@echo") and m:
            help_targets.add(m.group(1))

    return phony, targets, help_targets, lines


def test_makefile_targets_match_phony_and_help():
    phony, targets, help_targets, _ = _parse_makefile()
    # Every target shown in `make help` must have a real rule and be in .PHONY
    assert help_targets.issubset(targets), f"Missing rules for help targets: {help_targets - targets}"
    assert targets == phony, f".PHONY mismatch: missing={targets - phony}, extra={phony - targets}"
    # Every non-help target must be documented in `make help`
    non_help = targets - {"help"}
    assert non_help == help_targets, (
        f"Help drift: undocumented={non_help - help_targets}, ghost={help_targets - non_help}"
    )


def test_makefile_recipes_use_tabs_and_valid_clip_flag():
    _, targets, _, lines = _parse_makefile()
    for idx, line in enumerate(lines, start=1):
        if line.startswith(" ") and line.strip() and not line.lstrip().startswith("#"):
            raise AssertionError(f"Makefile line {idx} uses spaces instead of a TAB: {line!r}")

    text = MAKEFILE_PATH.read_text(encoding="utf-8")
    assert "--model vit_b32" not in text
    assert "--model-name openai/clip-vit-base-patch32" in text
    assert "mlflow-ui" in targets
    assert "mlflow-sync" in targets


def test_makefile_dry_run_all_targets():
    _, targets, _, _ = _parse_makefile()
    for target in sorted(targets):
        proc = subprocess.run(
            ["make", "-n", target],
            cwd=REPO_ROOT,
            capture_output=True,
            text=True,
            check=False,
        )
        assert proc.returncode == 0, f"make -n {target} failed: {proc.stderr}"
