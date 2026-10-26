---
description: Execute RQ1 CLIP and RQ2/RQ3 VLM benchmarks (supporting OpenAI, Claude, Gemini, or offline Mock) and regenerate versioned figures/tables.
---

Execute the benchmark pipeline requested by `$ARGUMENTS` (defaulting to offline `--mock` if no provider is specified):

1. Check `.env` or environment variables for `OPENAI_API_KEY`, `ANTHROPIC_API_KEY`, or `GEMINI_API_KEY`.
2. Run:
   - `PYTHONPATH=src python3 scripts/run_clip_baseline.py --dataset sample`
   - `PYTHONPATH=src python3 scripts/run_vlm_benchmark.py --dataset sample --model <model> --paradigm <zero-shot|few-shot|reference>`
   - `PYTHONPATH=src python3 scripts/run_failure_analysis.py`
3. Verify that generated evaluation JSONs in `outputs/` and figures/tables in `reports/` carry the active Semantic Version prefix from `src/spot_the_glitch/__init__.py`.
4. Remember CS 440 Academic Integrity Policy: never write or modify prose inside `✍️ [HUMAN-AUTHORED REPORT SECTION — NO AI]` cells.
