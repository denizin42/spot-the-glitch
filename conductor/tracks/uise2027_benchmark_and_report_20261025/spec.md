# Specification: End-to-End VLM vs. CLIP Visual QA Benchmark, FSM Test Oracle & UISE 2027 Report

## 1. Overview
This track governs the complete execution of **CS 440 Group 2's Final Project** (*"Spot the Glitch: Can Vision-Language Models Replace Manual Visual QA in Games?"*), from repository scaffolding and automated quality gates (`v0.1.0`–`v0.2.0`) through full-dataset experimentation (`VideoGameQA-Bench`, `GlitchBench`, `RefGlitch-Bench`) and the human-authored UISE 2027 workshop report (`v1.0.0`).

## 2. Deliverables & Acceptance Criteria
1. **Interactive Notebook & Reproducible Pipeline (`CS440_Group2_Final_Project.ipynb`):**
   - Executes top-to-bottom without errors, exporting SemVer-prefixed JSON evaluations (`outputs/eval_v*.json`), figures (`reports/figures/v*.png`), and LaTeX tables (`reports/tables/v*.tex`).
2. **RQ1 Lightweight CLIP Linear-Probe Baseline (`Issue #1`, `Issue #2`):**
   - Evaluates `5%`, `10%`, `20%`, and `50%` training splits across real gameplay frames and compares against VLM paradigms.
3. **RQ2 Multimodal VLM Cost & Alert-Fatigue Evaluation (`Issue #3`, `Issue #4`):**
   - Evaluates Zero-Shot, Few-Shot, and Reference-Based prompting across Gemini 2.5 Flash / GPT-4o / open VLMs, tracking `$ USD / 1,000 images` and testing the $\text{FPR} < 5\%$ threshold.
4. **RQ3 4-Category Glitch Failure Taxonomy & Two-Tier FSM Test Oracle (`Issue #5`, `Issue #6`):**
   - Dissects recall across **Clipping**, **Animation/Pose**, **Texture**, and **UI/HUD**, and calibrates `VisualQAOracleFSM` confidence thresholds while maintaining a **100% mutation score** (`9/9` mutants killed).
5. **100% Human-Authored Final Report (`Issue #7`, `Issue #8`):**
   - David, James, and Chris author all `✍️ [HUMAN-AUTHORED REPORT SECTION — NO AI]` blocks and the final UISE 2027 paper without AI prose generation.
