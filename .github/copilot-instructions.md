# GitHub Copilot & OpenAI IDE Instructions — `spot-the-glitch` (CS 440 Group 2)

1. **Read [`AGENTS.md`](../AGENTS.md) and [`CLAUDE.md`](../CLAUDE.md)** for full project context.
2. **CS 440 Academic Integrity Policy (MANDATORY):** Never generate, edit, or autocomplete report prose inside Markdown cells marked with `✍️ [HUMAN-AUTHORED REPORT SECTION — NO AI]` in `CS440_Group2_Final_Project.ipynb`. AI is strictly limited to code, tests, data pipelines, and plotting functions.
3. **Code Standards:**
   - Use clean top-level imports at the top of every Python module (never inline imports unless guarded optional SDK imports).
   - Follow Test-Driven Development (TDD) and run `make lint && make test && make mutation-test` before committing.
   - Maintain Semantic Versioning (`pyproject.toml`, `src/spot_the_glitch/__init__.py`, `CHANGELOG.md`).
4. **ZenHub Integration:** Reference GitHub/ZenHub Issues (`#1`–`#8`) using `Connects to #<issue>` or `Closes #<issue>` in PR descriptions.
