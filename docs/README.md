# Spot the Glitch Documentation Hub

Welcome to the technical documentation for **Spot the Glitch** (`v1.2.0`), an automated visual QA benchmark and two-tier test oracle comparing lightweight CLIP linear probes against multimodal Vision-Language Models (VLMs) on gameplay glitch datasets.

## Documentation Index

| Document | Scope |
| :--- | :--- |
| [Architecture Overview](./ARCHITECTURE.md) | Package layout, module dependency graph, class hierarchies, and API map |
| [Datasets & Sampling](./DATASETS.md) | VideoGameQA-Bench, GlitchBench, RefGlitch, static-image filtering, and stratified/balanced splits |
| [Models & Evaluation Pipeline](./MODELS_AND_EVALUATION.md) | CLIP linear probe, Gemini/OpenAI/Claude/Mock VLMs, REST + JPEG upload optimization, checkpointing, cost tracking, and MLflow tracking/tracing |
| [Results, Reproduction & Interpretation](./RESULTS_AND_INTERPRETATION.md) | Zero-cost inspection (`make mlflow-ui`), metric glossary, verified `v1.2.0` / `v1.1.0` tables, figure-to-RQ map, and experimental caveats |
| [Visual QA Oracle FSM & QA Gates](./ORACLE_FSM_AND_QA.md) | `VisualQAOracleFSM` state machine, alert-fatigue gating, 9-mutant mutation harness, and CI checks |
| [Multi-Agent AI & ZenHub Guide](./AI_AND_ZENHUB_GUIDE.md) | Claude Code, Codex/Copilot, Gemini CLI setup, and ZenHub issue workflow |

## Related Top-Level Files

- [Project README](../README.md) — Executive summary, quick start, and Group 2 roster
- [Changelog](../CHANGELOG.md) — Semantic Versioning release history (`v0.1.0` through `v1.2.0` + `Unreleased`)
- [Contributing Guide](../CONTRIBUTING.md) — Branch rules, code style, and PR review checklist

## End-to-End Pipeline Overview

```mermaid
flowchart LR
    Raw["Raw Datasets (VideoGameQA, GlitchBench, RefGlitch)"] --> Filter["Static Image Filter & Label Export"]
    Filter --> Split["Stratified & Balanced Samplers"]
    Split --> Clip["Stage 1: CLIP Linear Probe"]
    Split --> Vlm["Stage 2: Multimodal VLMs (Gemini, OpenAI, Claude, Mock)"]
    Clip --> Eval["BenchmarkEvaluator (Concurrency + JSONL Checkpoints)"]
    Vlm --> Eval
    Eval --> Metrics["Metrics, CostTracker & ErrorAnalyzer"]
    Clip --> Fsm["VisualQAOracleFSM Two-Tier Triage"]
    Vlm --> Fsm
    Metrics --> Artifacts["Versioned Artifacts (v1.2.0 JSON, PNG, LaTeX, MLflow)"]
    Fsm --> Artifacts
```
