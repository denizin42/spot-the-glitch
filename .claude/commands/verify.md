---
description: Run all static code checks, SemVer alignment, Notebook academic integrity guard, unit/FSM tests, and mutation tests.
---

Run the full verification suite for `spot-the-glitch` and report any failures:

1. Execute `make lint` to verify Semantic Versioning alignment, Python AST syntax, Jupyter Notebook academic integrity markers (`✍️ [HUMAN-AUTHORED REPORT SECTION — NO AI]`), and `ruff` lint rules.
2. Execute `make test` to run all `pytest` unit tests and `VisualQAOracleFSM` state transition tests.
3. Execute `make mutation-test` to run the 9-mutant fault-injection suite (`MutationTestingHarness`) and verify a 100.0% mutation score.
