#!/usr/bin/env python3
"""Pre-commit linter and static code checker for Spot the Glitch."""

import shutil
import subprocess
from pathlib import Path

from spot_the_glitch.utils.code_checker import run_all_static_checks

REPO_ROOT = Path(__file__).resolve().parent.parent


def main() -> int:
    print("=== Running Spot the Glitch Static Code Checker & Linter ===")
    passed, report_lines = run_all_static_checks(REPO_ROOT)
    for line in report_lines:
        print(f"  {line}")

    if not passed:
        return 1

    ruff_bin = shutil.which("ruff")
    if ruff_bin:
        print("  [RUN]  Ruff Linter (ruff check src/ tests/ scripts/)")
        res = subprocess.run(
            [ruff_bin, "check", "src/", "tests/", "scripts/"],
            cwd=str(REPO_ROOT),
            check=False,
        )
        if res.returncode != 0:
            print("  [FAIL] Ruff linter reported issues.")
            return res.returncode
        print("  [PASS] Ruff Linter clean.")

    print("=== All Static Checks & Linter Rules Passed ===")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
