---
name: Benchmark Experiment Result
about: Log benchmark results for the UISE 2027 paper
title: "[EVAL] Model: <Model Name> on <Dataset>"
labels: benchmark, experiment
assignees: ''
---

### Experiment Overview
- **Date:**
- **Model:** (e.g., Gemini 2.5 Flash, GPT-4o, CLIP ViT-B/32 Linear Probe)
- **Dataset:** (e.g., VideoGameQA-Bench, GlitchBench, RefGlitch)
- **Prompt Type:** (Zero-shot / Few-shot CoT / Reference-guided Pair)
- **Training Split (for probe):** (e.g., 5%, 10%, 20%, 100%)

### Results Summary
| Metric | Value |
| :--- | :--- |
| **Accuracy** | % |
| **False Positive Rate (FPR)** | % |
| **False Negative Rate (FNR)** | % |
| **Precision** | % |
| **Recall** | % |
| **F1 Score** | |
| **Inference Cost / Image** | $ |

### Taxonomy Failure Breakdown (Missed Glitches)
- **Clipping:** /
- **Animation / Pose:** /
- **Texture / Rendering:** /
- **UI / HUD:** /

### Key Observations & Discussion Points
<!-- What surprised you? Where did the model stumble? -->
