---
description: Pick up a ZenHub / GitHub issue (#1-#8), create a feature branch, sync Conductor track status, and prepare a PR.
---

Work on the ZenHub / GitHub Issue specified in `$ARGUMENTS`:

1. Inspect the issue details using `gh issue view $ARGUMENTS`.
2. Create a dedicated feature branch off `main` (e.g., `git checkout -b feat/issue-$ARGUMENTS-short-name`). Never commit or push directly to `main`.
3. Update the corresponding task in `conductor/tracks/uise2027_benchmark_and_report_20261025/plan.md` to `[~]` (In Progress).
4. Follow Test-Driven Development (TDD): write the failing test in `tests/` first, implement the solution in `src/spot_the_glitch/`, and run `make lint && make test && make mutation-test`.
5. Update `CHANGELOG.md` (Keep a Changelog format) and `README.md`.
6. When opening a Pull Request with `gh pr create`, include `Connects to #$ARGUMENTS` or `Closes #$ARGUMENTS` in the PR body so ZenHub automatically transitions the issue pipeline on the board.
