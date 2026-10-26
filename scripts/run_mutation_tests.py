#!/usr/bin/env python3
"""CLI runner for the Spot the Glitch mutation testing suite."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from spot_the_glitch import __version__, format_semver_tag
from spot_the_glitch.evaluation.mutation_runner import MutationTestingHarness


def main() -> int:
    harness = MutationTestingHarness()
    report = harness.run_all()
    ver = format_semver_tag(__version__)
    print(f"\n=== Spot the Glitch ({ver}) Mutation Testing Report ===\n")
    print(report.to_markdown_table())
    if report.survived_mutants > 0:
        print(f"\n[FAIL] {report.survived_mutants} mutant(s) survived!")
        return 1
    print("\n[PASS] 100.0% of injected mutants were killed by the test oracle.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
