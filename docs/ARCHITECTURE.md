# System Architecture

This document maps the Python package layout, module dependencies, and core class hierarchies in [`src/spot_the_glitch/`](../src/spot_the_glitch/).

## Package Dependency Graph

```mermaid
flowchart TD
    Notebook["CS440_Group2_Final_Project.ipynb"] --> Datasets["datasets (loaders, filtering, samplers)"]
    Notebook --> Models["models (CLIP probe, Gemini, OpenAI, Claude, Mock)"]
    Notebook --> Evaluation["evaluation (evaluator, metrics, cost_tracker, fsm, mutation)"]
    Notebook --> Analysis["analysis (taxonomy, error_analyzer, visualizer)"]
    Scripts["CLI Scripts (scripts/*.py)"] --> Datasets
    Scripts --> Models
    Scripts --> Evaluation
    Scripts --> Analysis
    Datasets --> Taxonomy["analysis.taxonomy (GlitchCategory)"]
    Models --> BaseData["datasets.base (GlitchSample)"]
    Models --> Prompts["models.prompts (build_prompt, parse_vlm_json_response)"]
    Models --> ImageUtils["utils.image_utils (load_image, resize_with_aspect)"]
    Evaluation --> Models
    Evaluation --> Analysis
    Utils["utils.code_checker (SemVer, AST, Integrity Guard)"] --> Scripts
```

## Core Class Hierarchies

### Dataset Loaders

```mermaid
classDiagram
    class GlitchSample {
        +str sample_id
        +Path image_path
        +bool is_glitched
        +GlitchCategory glitch_type
        +str game_name
        +Optional~Path~ reference_image_path
        +load_image() Image
        +load_reference_image() Optional~Image~
    }
    class BaseGlitchDataset {
        +Path root_dir
        +str split
        +samples List~GlitchSample~
        +filter_by_glitch_type(glitch_type) List~GlitchSample~
        +get_distribution() Dict
        +stratified_split(train_ratio, random_seed) Tuple
    }
    class VideoGameQABenchDataset {
        +_load()
        +_load_parquet(parquet_files)
    }
    class GlitchBenchDataset {
        +_load()
    }
    class RefGlitchDataset {
        +_load()
    }
    class SampleGlitchDataset {
        +_load()
    }
    BaseGlitchDataset <|-- VideoGameQABenchDataset
    BaseGlitchDataset <|-- GlitchBenchDataset
    BaseGlitchDataset <|-- RefGlitchDataset
    BaseGlitchDataset <|-- SampleGlitchDataset
    BaseGlitchDataset o-- GlitchSample
```

### Detectors & VLM Providers

```mermaid
classDiagram
    class BaseGlitchDetector {
        +str model_name
        +predict(sample)* PredictionResult
        +predict_batch(samples) List~PredictionResult~
    }
    class CLIPLinearProbeDetector {
        +CLIPFeatureExtractor feature_extractor
        +float c_param
        +bool is_trained
        +fit(train_samples, train_split) Dict
        +predict(sample) PredictionResult
    }
    class MockVLMDetector {
        +float accuracy_target
        +str paradigm
        +predict(sample) PredictionResult
    }
    class BaseVLMDetector {
        +Optional~str~ api_key
        +str paradigm
        #_has_valid_api_key() bool
        #_require_client() Any
        #_prepare_vlm_inputs(sample, max_dim) Tuple
    }
    class GeminiVLMDetector {
        +_create_client() Any
        +predict(sample) PredictionResult
    }
    class OpenAIVLMDetector {
        +_create_client() Any
        +predict(sample) PredictionResult
    }
    class ClaudeVLMDetector {
        +_create_client() Any
        +predict(sample) PredictionResult
    }
    BaseGlitchDetector <|-- CLIPLinearProbeDetector
    BaseGlitchDetector <|-- MockVLMDetector
    BaseGlitchDetector <|-- BaseVLMDetector
    BaseVLMDetector <|-- GeminiVLMDetector
    BaseVLMDetector <|-- OpenAIVLMDetector
    BaseVLMDetector <|-- ClaudeVLMDetector
```

## Module Reference

| Subpackage | Module | Responsibility |
| :--- | :--- | :--- |
| `datasets` | [`base.py`](../src/spot_the_glitch/datasets/base.py) | `GlitchSample`, `BaseGlitchDataset`, `stratified_split`, `stratified_subsample`, `balanced_category_subsample` |
| `datasets` | [`filtering.py`](../src/spot_the_glitch/datasets/filtering.py) | Static-image decoder & non-destructive raw dataset filter |
| `datasets` | [`videogameqa.py`](../src/spot_the_glitch/datasets/videogameqa.py) | JSON and HuggingFace Parquet loader for VideoGameQA-Bench |
| `datasets` | [`glitchbench.py`](../src/spot_the_glitch/datasets/glitchbench.py) | GlitchBench loader + `export_glitchbench_category_labels` Parquet exporter |
| `datasets` | [`refglitch.py`](../src/spot_the_glitch/datasets/refglitch.py) | Paired test/reference loader with safe string-boolean parsing |
| `datasets` | [`synthetic_fixtures.py`](../src/spot_the_glitch/datasets/synthetic_fixtures.py) | Built-in 7-sample synthetic fixture generator for offline CI |
| `datasets` | [`registry.py`](../src/spot_the_glitch/datasets/registry.py) | `get_dataset()` factory resolving dataset names and root paths |
| `models` | [`base.py`](../src/spot_the_glitch/models/base.py) | `PredictionResult`, `BaseGlitchDetector`, `BaseVLMDetector`, `_parse_confidence`, `build_vlm_prediction_result` |
| `models` | [`clip_baseline.py`](../src/spot_the_glitch/models/clip_baseline.py) | HuggingFace `AutoModel`/`AutoProcessor` (`CLIP ViT-B/32`, `SigLIP-base-p16`, `1280`-dim multi-backbone fusion) + 5-fold CV `fit_calibrated()` `liblinear` probe |
| `models` | [`prompts.py`](../src/spot_the_glitch/models/prompts.py) | Zero-shot, few-shot CoT, reference-based, and `conservative` low-FPR prompts + resilient JSON parser |
| `models` | [`vlm_gemini.py`](../src/spot_the_glitch/models/vlm_gemini.py) | Gemini REST multimodal wrapper with 640px JPEG compression, retry backoff, empty-candidate recovery, and MLflow GenAI tracing |
| `models` | [`vlm_openai.py`](../src/spot_the_glitch/models/vlm_openai.py) | OpenAI (`gpt-6-luna`, `gpt-5-mini`, `gpt-4.1-mini`, `gpt-4o-mini`, `gpt-4o`) Vision wrapper with `max_completion_tokens=1536`, retry, and MLflow GenAI tracing |
| `models` | [`vlm_claude.py`](../src/spot_the_glitch/models/vlm_claude.py) | Anthropic Claude (`claude-sonnet-5-5`, `claude-haiku-5-5`, `claude-3-5-sonnet-latest`) Vision Messages wrapper |
| `models` | [`vlm_replay.py`](../src/spot_the_glitch/models/vlm_replay.py) | `SavedEvalReplayDetector` zero-key replay of saved `eval_v*.json` and `.ckpt_v*.jsonl` artifacts |
| `models` | [`vlm_mock.py`](../src/spot_the_glitch/models/vlm_mock.py) | Deterministic `zlib.crc32` paradigm-aware mock detector |
| `evaluation` | [`evaluator.py`](../src/spot_the_glitch/evaluation/evaluator.py) | Concurrent `BenchmarkEvaluator`, `(image_path, sample_id)` JSONL checkpoints, `parse_failure_count`, and `run_tag` isolation |
| `evaluation` | [`metrics.py`](../src/spot_the_glitch/evaluation/metrics.py) | Confusion matrix counts, Accuracy, FPR, FNR, Precision, Recall, Specificity, F1 |
| `evaluation` | [`cost_tracker.py`](../src/spot_the_glitch/evaluation/cost_tracker.py) | Token and local-compute USD pricing registry with longest-prefix lookup |
| `evaluation` | [`fsm.py`](../src/spot_the_glitch/evaluation/fsm.py) | Deterministic `VisualQAOracleFSM` two-tier triage state machine |
| `evaluation` | [`mutation_runner.py`](../src/spot_the_glitch/evaluation/mutation_runner.py) | 9-mutant fault-injection harness verifying 100% test-oracle kill rate |
| `evaluation` | [`mlflow_tracker.py`](../src/spot_the_glitch/evaluation/mlflow_tracker.py) | CI-safe local SQLite MLflow experiment tracker (`mlruns/mlflow.db`) |
| `evaluation` | [`mlflow_tracing.py`](../src/spot_the_glitch/evaluation/mlflow_tracing.py) | Opt-in MLflow 3.x GenAI span tracing (`CHAIN` / `TOOL` / `LLM` + `record_vlm_span_outputs`) |
| `analysis` | [`taxonomy.py`](../src/spot_the_glitch/analysis/taxonomy.py) | `GlitchCategory` enum and keyword/GlitchBench taxonomy normalizer |
| `analysis` | [`error_analyzer.py`](../src/spot_the_glitch/analysis/error_analyzer.py) | `ErrorAnalyzer` and `FailureReport` per-category recall & FP/FN cataloging |
| `analysis` | [`visualizer.py`](../src/spot_the_glitch/analysis/visualizer.py) | Matplotlib figures (scaling, comparison, Pareto, taxonomy, tuning progression, All-vs-All matrix, 2-panel FSM triage), LaTeX table generator with escaping, and SemVer exporters |
| `utils` | [`code_checker.py`](../src/spot_the_glitch/utils/code_checker.py) | Static SemVer alignment, secret scanning, academic-integrity guard, and multi-agent hygiene checker |
| `utils` | [`image_utils.py`](../src/spot_the_glitch/utils/image_utils.py) | RGB loading, aspect-ratio resizing, and base64 JPEG encoding |
