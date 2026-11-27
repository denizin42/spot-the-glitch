# Models, Prompt Paradigms & Evaluation Pipeline

This document describes the baseline and VLM detector implementations, live-API reliability optimizations, cost accounting, and the checkpointed concurrent evaluation orchestrator.

## Concurrent Evaluation & Checkpoint Resume Flow

```mermaid
sequenceDiagram
    participant Caller as Notebook or CLI
    participant Eval as BenchmarkEvaluator
    participant Ckpt as JSONL Checkpoint
    participant Pool as ThreadPoolExecutor
    participant Det as BaseGlitchDetector
    participant Cost as CostTracker
    participant Err as ErrorAnalyzer

    Caller->>Eval: evaluate(samples, paradigm, max_workers, resume, run_tag)
    Eval->>Cost: reset()
    alt resume is True and checkpoint exists
        Eval->>Ckpt: Load completed predictions by (image_path, sample_id)
    end
    Eval->>Pool: Submit pending samples
    loop Each pending sample
        Pool->>Det: predict(sample)
        Det-->>Pool: PredictionResult
        Pool->>Ckpt: Thread-locked append JSON line
    end
    Eval->>Eval: Reconstruct pred_dicts in original sample order
    Eval->>Cost: record_inference(prompt_tokens, completion_tokens, image_count=1)
    Eval->>Err: analyze(samples, pred_dicts)
    Eval-->>Caller: Save versioned eval JSON artifact in outputs/
```

## Implemented Detectors

| Detector | Module | Backbone / Transport | Key Implementation Details |
| :--- | :--- | :--- | :--- |
| `CLIPLinearProbeDetector` | [`clip_baseline.py`](../src/spot_the_glitch/models/clip_baseline.py) | `AutoModel` / `AutoProcessor`: `openai/clip-vit-base-patch32`, `google/siglip-base-patch16-224`, or multi-backbone `backbone_names` (`CLIP+SigLIP 1280d`, `mps`/`cuda`/`cpu`) with offline fallback | L2-normalized `float64` embeddings (3-layer cache) trained with `LogisticRegression(solver="liblinear")`; zero-leakage 5-fold CV `fit_calibrated()` supports strict `FPR < target_fpr` gating or unconstrained `0.30–0.90` max-F1 threshold sweep |
| `GeminiVLMDetector` | [`vlm_gemini.py`](../src/spot_the_glitch/models/vlm_gemini.py) | Google Gemini (`gemini-3.8-flash` notebook default) over **REST** | Resizes frames to `max_dim=640` and sends inline JPEG blobs (`quality=80`, ~77 KB vs. ~1.55 MB PNG), JSON mode (`temperature=0.0`), `120s` timeout, 5-attempt exponential retry on `429`/`503`/`504`/timeouts, empty-candidate recovery, and `thoughts_token_count` accounting |
| `OpenAIVLMDetector` | [`vlm_openai.py`](../src/spot_the_glitch/models/vlm_openai.py) | OpenAI `gpt-6-luna` / `gpt-5-mini` / `gpt-4.1-mini` / `gpt-4o-mini` / `gpt-4o` | Base64 JPEG vision messages with `response_format={"type": "json_object"}`, `max_completion_tokens=1536`, 5-attempt exponential retry on `429`/5xx/timeouts, and opt-in MLflow GenAI `LLM` span tracing (`openai_vlm_predict`) |
| `ClaudeVLMDetector` | [`vlm_claude.py`](../src/spot_the_glitch/models/vlm_claude.py) | Anthropic `claude-sonnet-5-5` / `claude-haiku-5-5` / `claude-3-5-sonnet-latest` | Base64 JPEG Anthropic Messages API blocks with exponential retry |
| `SavedEvalReplayDetector` | [`vlm_replay.py`](../src/spot_the_glitch/models/vlm_replay.py) | Zero-key cached replay (`outputs/eval_v*.json` & `.ckpt_v*.jsonl`) | Replays teammate/cached predictions, tokens, and costs across machines when `USE_LIVE_* = False` or API key is unset (`$0.00`) |
| `MockVLMDetector` | [`vlm_mock.py`](../src/spot_the_glitch/models/vlm_mock.py) | Offline deterministic simulation | Uses `zlib.crc32(sample_id)` with paradigm-dependent accuracy boosts and token counts |

## Prompting Paradigms & Defensive Response Coercion

[`src/spot_the_glitch/models/prompts.py`](../src/spot_the_glitch/models/prompts.py) defines four paradigms routed via `build_prompt(paradigm, has_reference)`:

1. **`zero-shot`**: Single-frame inspection returning JSON keys `is_glitched`, `confidence`, `glitch_type`, `explanation`.
2. **`few-shot`**: Step-by-step Chain-of-Thought (CoT) reasoning adding a `reasoning` field prior to the final verdict.
3. **`reference-based`**: Pairwise comparison against a clean reference screenshot when `sample.reference_image_path` is provided (adding `discrepancy`).
4. **`conservative`**: Strict low-false-positive (`< 5%` target) QA gatekeeper prompt defaulting to `is_glitched: false` unless objective defect evidence is visible.

To prevent live LLM schema drift from aborting batch runs, [`src/spot_the_glitch/models/base.py`](../src/spot_the_glitch/models/base.py) applies defensive coercion in `build_vlm_prediction_result`:

- **Qualitative & percentage confidence parsing (`_parse_confidence`)**: Maps `"very high"` (`0.95`), `"high"` (`0.90`), `"medium"` (`0.60`), `"low"` (`0.30`), percentage strings (`"85%"`), and `0–100` numeric scales into `[0.0, 1.0]`.
- **Safe boolean coercion**: Parses string values `"false"`, `"0"`, `"no"` as `False` rather than Python truthy strings.
- **Null category normalization**: Maps `is_glitched=False` with `"glitch_type": null` to `GlitchCategory.CLEAN` instead of `OTHER`.
- **Parse-failure visibility (`parse_failed`)**: Flags malformed/empty VLM JSON responses with `metadata["parse_failed"] = True` and tracks `parse_failure_count` in `BenchmarkEvaluator` rather than silently hiding failed parses as clean predictions.
- **Client initialization guards**: Rejects template `.env` keys (`your_*_here`), distinguishes missing optional SDKs from missing API keys, and allows injected stub `_client` objects in minimal CI environments.

## Cost Accounting (`CostTracker`)

[`src/spot_the_glitch/evaluation/cost_tracker.py`](../src/spot_the_glitch/evaluation/cost_tracker.py) tracks token spend and per-image compute estimates with longest-prefix lookup (so `clip-linear-probe(openai/clip-vit-base-patch32)` resolves to `clip-linear-probe`):

| Registry Key | Input ($ / 1M tok) | Output ($ / 1M tok) | Local Image Compute ($ / img) |
| :--- | :---: | :---: | :---: |
| `clip-linear-probe` | `$0.00` | `$0.00` | `$0.000005` |
| `gemini-4-carbon` | `$2.00` | `$10.00` | — |
| `gemini-4-neon` | `$3.00` | `$15.00` | — |
| `gemini-4-hydrogen` | `$1.50` | `$7.50` | — |
| `gemini-3.8-flash` | `$0.75` | `$3.75` | — |
| `gemini-3.5-flash-lite` | `$0.30` | `$2.50` | — |
| `gemini-3.1-flash-lite` | `$0.25` | `$1.50` | — |
| `gemini-2.5-flash-lite` | `$0.10` | `$0.40` | — |
| `gemini-2.5-flash` | `$0.30` | `$2.50` | — |
| `gpt-6-luna` | `$0.10` | `$0.50` | — |
| `gpt-5-mini` | `$0.25` | `$2.00` | — |
| `gpt-4.1-mini` | `$0.40` | `$1.60` | — |
| `gpt-4o-mini` | `$0.15` | `$0.60` | — |
| `gpt-4o` | `$2.50` | `$10.00` | — |
| `claude-3-5-sonnet-latest` | `$3.00` | `$15.00` | — |
| `mock-vlm` | `$0.00` | `$0.00` | `$0.00` |

## Checkpoint & Output Naming Convention

Passing `run_tag` isolates multi-dataset runs inside `outputs/`:

- Default (`run_tag=None`):
  - Checkpoint: `outputs/.ckpt_v1.3.0_<model>_<paradigm>.jsonl`
  - Final artifact: `outputs/eval_v1.3.0_<model>_<paradigm>.json`
- Tagged (`run_tag="glitchbench"`):
  - Checkpoint: `outputs/.ckpt_v1.3.0_glitchbench_<model>_<paradigm>.jsonl`
  - Final artifact: `outputs/eval_v1.3.0_glitchbench_<model>_<paradigm>.json`

## Local MLflow Experiment Tracking (`MLflowExperimentTracker`)

[`src/spot_the_glitch/evaluation/mlflow_tracker.py`](../src/spot_the_glitch/evaluation/mlflow_tracker.py) provides optional, CI-safe local SQLite tracking (`sqlite:///mlruns/mlflow.db`) with zero external service accounts required:

- **Automatic logging during evaluation:** Pass `mlflow_tracker=MLflowExperimentTracker()` to `BenchmarkEvaluator(...)` to log params, accuracy/FPR/F1/cost metrics, non-empty taxonomy recalls, `meets_5pct_fpr`, and the saved JSON artifact automatically.
- **Idempotent backfill:** Run `make mlflow-sync` (or `PYTHONPATH=src python3 scripts/sync_mlflow.py --version v1.3.0`) to import saved `outputs/eval_*.json` runs plus matching `reports/figures/v*.png` and `reports/tables/v*.tex` artifacts without creating duplicates.
- **GenAI Tracing (`workflowType=genai`):** [`src/spot_the_glitch/evaluation/mlflow_tracing.py`](../src/spot_the_glitch/evaluation/mlflow_tracing.py) provides opt-in, CI-safe span instrumentation (`visual_qa_oracle_fsm` `CHAIN` -> `clip_linear_probe` `TOOL` + `gemini_vlm_predict` / `openai_vlm_predict` `LLM` with `mlflow.chat.tokenUsage`, model/provider tags, and root previews). Run `make mlflow-trace` to send and verify a live traced prediction into `sqlite:///mlruns/mlflow.db` Experiment `1` (`spot-the-glitch`).
- **Browse runs & GenAI traces locally:** Run `make mlflow-ui` and open `http://127.0.0.1:5000/#/experiments/1/overview?workflowType=genai` (or `/runs`).
