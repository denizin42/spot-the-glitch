# Visual QA Oracle FSM, Mutation Testing & CI Gates

This document covers the formal test-oracle state machine, alert-fatigue suppression workflow, fault-injection mutation testing suite, and automated static/CI verification gates.

## Formal State Machine (`VisualQAOracleFSM`)

[`src/spot_the_glitch/evaluation/fsm.py`](../src/spot_the_glitch/evaluation/fsm.py) models the two-tier automated QA pipeline as a deterministic Finite State Machine. Illegal transitions raise `InvalidStateTransitionError`, and every state transition is recorded as a `TransitionRecord`.

```mermaid
stateDiagram-v2
    [*] --> IDLE
    IDLE --> INGESTING_FRAME: LOAD_FRAME
    INGESTING_FRAME --> RUNNING_CLIP_PROBE: FRAME_VALID
    INGESTING_FRAME --> QUARANTINED_ERROR: FRAME_CORRUPT
    RUNNING_CLIP_PROBE --> VERIFIED_CLEAN: CLIP_CONFIDENT_CLEAN
    RUNNING_CLIP_PROBE --> ESCALATING_TO_VLM: CLIP_AMBIGUOUS_OR_ANOMALY
    ESCALATING_TO_VLM --> VERIFIED_CLEAN: VLM_CONFIRMED_CLEAN
    ESCALATING_TO_VLM --> CLASSIFYING_TAXONOMY: VLM_DETECTED_ANOMALY
    ESCALATING_TO_VLM --> QUARANTINED_ERROR: VLM_ERROR
    CLASSIFYING_TAXONOMY --> FLAGGED_GLITCH: TAXONOMY_CONFIRMED
    CLASSIFYING_TAXONOMY --> SUPPRESSED_ALERT: ALERT_FATIGUE_SUPPRESSED
    VERIFIED_CLEAN --> IDLE: RESET
    FLAGGED_GLITCH --> IDLE: RESET
    SUPPRESSED_ALERT --> IDLE: RESET
    QUARANTINED_ERROR --> IDLE: RESET
```

## Two-Tier Triage & Alert-Fatigue Decision Flow

```mermaid
flowchart TD
    Start["Load Gameplay Screenshot"] --> Valid{"Image Decodable?"}
    Valid -- "No" --> Quarantine["QUARANTINED_ERROR"]
    Valid -- "Yes" --> Stage1["Stage 1: CLIP Linear Probe"]
    Stage1 --> CleanGate{"Clean and Confidence >= 0.90?"}
    CleanGate -- "Yes (Fast Path)" --> VerifiedClean["VERIFIED_CLEAN (Skip VLM Cost)"]
    CleanGate -- "No (Escalate)" --> Stage2["Stage 2: Multimodal VLM"]
    Stage2 --> VlmOk{"VLM Call Succeeded?"}
    VlmOk -- "No" --> Quarantine
    VlmOk -- "Yes" --> GlitchCheck{"VLM Predicted Glitch?"}
    GlitchCheck -- "No" --> VerifiedClean
    GlitchCheck -- "Yes" --> AlertGate{"Confidence >= min_alert_confidence and Category != CLEAN?"}
    AlertGate -- "Yes" --> Flagged["FLAGGED_GLITCH (File QA Ticket)"]
    AlertGate -- "No" --> Suppressed["SUPPRESSED_ALERT (Prevent Alert Fatigue)"]
```

In [`CS440_Group2_Final_Project.ipynb`](../CS440_Group2_Final_Project.ipynb) Step 7A, `ReplayDetector` wraps saved Stage 1 (CLIP / SigLIP / fused probes) and Stage 2 (Gemini / OpenAI VLM) predictions so the full All-vs-All Stage 1 × Stage 2 FSM matrix (`plot_all_vs_all_matrix()` and `plot_fsm_triage_and_matrix()`) runs at `$0.00` without re-querying APIs.

## Fault-Injection Mutation Testing Catalog

[`src/spot_the_glitch/evaluation/mutation_runner.py`](../src/spot_the_glitch/evaluation/mutation_runner.py) injects **9 targeted mutants** (`make mutation-test`) and verifies a **100.0% mutation score (9/9 killed)**:

| Mutant ID | Component | Injected Fault |
| :--- | :--- | :--- |
| `MUT_01_FPR_DENOMINATOR` | `metrics` | Swaps FPR denominator from `(FP + TN)` to `(TP + FN + 1)` |
| `MUT_02_FNR_INVERTED` | `metrics` | Inverts FNR formula to `1.0 - FNR` |
| `MUT_03_PRECISION_RECALL_SWAP` | `metrics` | Swaps Precision and Recall on asymmetric confusion matrices |
| `MUT_04_ACCURACY_OMITS_TN` | `metrics` | Computes Accuracy as `TP / N` instead of `(TP + TN) / N` |
| `MUT_05_F1_ARITHMETIC_MEAN` | `metrics` | Replaces harmonic mean with arithmetic mean `(P + R) / 2` |
| `MUT_06_FSM_BYPASS_ALERT_GUARD` | `fsm` | Fires `TAXONOMY_CONFIRMED` when confidence is below `min_alert_confidence` |
| `MUT_07_FSM_SWALLOW_ILLEGAL_EVENT` | `fsm` | Swallows `InvalidStateTransitionError` on illegal transition |
| `MUT_08_TAXONOMY_ALIAS_MISMAP` | `taxonomy` | Maps `"geometry_penetration"` alias to `CLEAN` instead of `CLIPPING` |
| `MUT_09_COST_TRACKER_ZERO_BILLING` | `cost_tracker` | Returns `$0.00` for paid commercial VLM token usage |

## Pre-Commit & CI Quality Pipeline

```mermaid
flowchart LR
    Commit["git commit / PR push"] --> SemVer["SemVer Alignment Check (pyproject, yaml, __init__)"]
    SemVer --> SecretAST["AST Syntax & Secret Leak Scan"]
    SecretAST --> Integrity["Notebook Academic Integrity Guard (Human-Only Prose)"]
    Integrity --> AgentSync["Multi-Agent & ZenHub Hygiene Check"]
    AgentSync --> Ruff["Ruff Static Linter (src/, tests/, scripts/)"]
    Ruff --> Pytest["Pytest Suite (123 Unit, FSM, & Mutation Tests)"]
    Pytest --> Pass["Ready to Merge / Tag Release"]
```

Run the full local verification pipeline anytime:

```bash
python3 scripts/lint_and_check.py
PYTHONPATH=src pytest tests/ -q --tb=short
python3 scripts/run_mutation_tests.py
```
