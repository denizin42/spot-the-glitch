# Datasets, Filtering & Sampling Pipelines

Spot the Glitch combines multiple peer-reviewed visual game-QA datasets with built-in synthetic fixtures so experiments scale from offline unit tests to real gameplay benchmarks without modifying raw downloads.

## Ingestion & Filtering Flow

```mermaid
flowchart TD
    Download["scripts/download_datasets.sh (skips large videos)"] --> RawDir["data/raw/ (read-only raw downloads)"]
    RawDir --> FilterCLI["scripts/filter_datasets.py (--apply)"]
    FilterCLI --> VGQAOut["filtered_images/videogameqa (1,686 static frames + annotations/test.json)"]
    FilterCLI --> GBOut["filtered_images/glitchbench (607 static frames + ids.json)"]
    FilterCLI --> RGOut["filtered_images/refglitch (paired test + reference frames)"]
    RawDir --> GBLabels["export_glitchbench_category_labels()"]
    GBLabels --> GBLabelsFile["filtered_images/glitchbench/labels.json (607 category + game labels)"]
    GBOut --> GBLoader["GlitchBenchDataset"]
    GBLabelsFile --> GBLoader
    VGQAOut --> VGQALoader["VideoGameQABenchDataset"]
    RGOut --> RGLoader["RefGlitchDataset"]
```

## Dataset Inventory & Ground-Truth Coverage

| Dataset | Filtered Size | Clean vs. Glitched | Taxonomy Ground Truth | Primary Role |
| :--- | :---: | :--- | :--- | :--- |
| **VideoGameQA-Bench** | 1,686 | 802 clean, 884 glitched | `clipping` (384), `other` (500 binary `GlitchDetection`), `clean` (802) | **RQ1 & RQ2** balanced binary detection, FPR alert-fatigue, and CLIP scaling |
| **GlitchBench** | 607 | 607 glitched (`description="secret"`) | All 4 core categories via `glitch-type` column (`433` Clipping/Physics, `83` Animation/Pose, `70` Texture/Rendering, `21` UI/Camera/Lighting) | **RQ3** 4-category glitch failure taxonomy recall |
| **RefGlitch-Bench** | Gated (`HF_TOKEN`) | Paired test + clean reference frames | `clipping`, `floating`, `lighting`, `missing_obj`, `texture` | Optional paired reference-frame evaluation in Step 7C |
| **Sample Fixtures** | 7 | 3 clean, 4 glitched | All 4 core categories + clean reference frame | Offline unit tests, CI, and smoke tests |

## Anti-Leakage Splitting & Subsampling Flow

```mermaid
flowchart LR
    VGQA["VideoGameQA-Bench (1,686)"] --> StratSplit["stratified_split(train_ratio=0.50, seed=42)"]
    StratSplit --> TrainPool["train_pool (843)"]
    StratSplit --> EvalFull["eval_samples (843)"]
    TrainPool --> ClipTrain["CLIP Linear Probe (5%, 10%, 20%, 50% splits)"]
    EvalFull --> ClipScale["Step 3: Full 843-Sample CLIP Scaling"]
    EvalFull --> Subsample["stratified_subsample(limit=150, seed=42)"]
    Subsample --> AlignedEval["Step 4B/5/7: Apples-to-Apples CLIP-20% vs. Live VLM"]
    GB["GlitchBench Labeled (607)"] --> BalSample["balanced_category_subsample(per_category=21, seed=42)"]
    BalSample --> RQ3Eval["Step 6: Balanced 84-Sample 4-Category RQ3 Recall"]
```

## Taxonomy Normalization (`GlitchCategory.from_str`)

[`src/spot_the_glitch/analysis/taxonomy.py`](../src/spot_the_glitch/analysis/taxonomy.py) normalizes raw dataset labels and VLM JSON predictions into six canonical enum values:

| Canonical Category | Display Name | Matched Keywords / GlitchBench Labels |
| :--- | :--- | :--- |
| `clipping` | Clipping / Geometry Penetration | `clip`, `intersect`, `fall_through`, `penetrat`, `float`, `collision`, `physics`, `spawn` (`Physics, Collision, and Spawn [Issues]`) |
| `animation_pose` | Animation / Skeleton / Pose | `t_pose`, `a_pose`, `pose`, `animat`, `ragdoll`, `rigging`, `joint` (`Animation and Pose [Errors]`) |
| `texture` | Texture / Material / Shading | `texture`, `checkerboard`, `purple`, `magenta`, `uv`, `shading`, `flicker`, `rendering` (`Rendering and Texture [Issues]`) |
| `ui` | UI / HUD Artifacts | `ui`, `hud`, `minimap`, `health`, `text`, `font`, `crosshair`, `user_interface`, `camera`, `lighting` (`Camera, User Interface and Lighting [Issues]`) |
| `clean` | Clean / Normal Gameplay | `clean`, `normal`, `none`, `no_glitch`, `intended` |
| `other` | Other / Semantic Bugs | Fallback for binary-only labels (`BugDetection`, `GlitchDetection`) or unrecognized strings |

## Filtering & Label Export Commands

```bash
# 1. Preview filtering report without modifying disk
python3 scripts/filter_datasets.py

# 2. Write static-image datasets into data/processed/filtered_images/
python3 scripts/filter_datasets.py --apply

# 3. Export GlitchBench 4-category labels.json from raw Parquet metadata
PYTHONPATH=src python3 -c '
from pathlib import Path
from spot_the_glitch.datasets.glitchbench import export_glitchbench_category_labels
export_glitchbench_category_labels(
    Path("data/raw/glitchbench"),
    Path("data/processed/filtered_images/glitchbench"),
)
'
```
