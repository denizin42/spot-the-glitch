#!/usr/bin/env python3
"""Run a traced two-tier VisualQAOracleFSM operation and verify persisted MLflow GenAI trace."""

import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from spot_the_glitch.datasets.registry import get_dataset
from spot_the_glitch.evaluation.fsm import VisualQAOracleFSM
from spot_the_glitch.evaluation.mlflow_tracing import (
    disable_mlflow_tracing,
    enable_mlflow_tracing,
    flush_traces,
    get_last_trace_id,
)
from spot_the_glitch.models.clip_baseline import CLIPLinearProbeDetector
from spot_the_glitch.models.vlm_gemini import GeminiVLMDetector
from spot_the_glitch.models.vlm_mock import MockVLMDetector


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run a traced VisualQAOracleFSM prediction consolidated into mlruns/mlflow.db."
    )
    parser.add_argument("--dataset", type=str, default="videogameqa")
    parser.add_argument("--model", type=str, default="gemini-3.8-flash")
    parser.add_argument(
        "--paradigm",
        type=str,
        default="few-shot",
        choices=["zero-shot", "few-shot", "reference-based"],
    )
    parser.add_argument("--experiment-id", type=str, default="1")
    parser.add_argument("--tracking-uri", type=str, default=None)
    parser.add_argument("--samples", type=int, default=1)
    parser.add_argument("--mock", action="store_true", help="Use MockVLMDetector instead of live API")
    return parser.parse_args()


def main() -> None:
    try:
        from dotenv import load_dotenv

        load_dotenv(Path(__file__).resolve().parent.parent / ".env", override=True)
    except ImportError:
        pass

    import mlflow

    args = parse_args()
    repo_root = Path(__file__).resolve().parent.parent
    tracking_uri = enable_mlflow_tracing(
        tracking_uri=args.tracking_uri,
        experiment_id=args.experiment_id,
    )

    try:
        filtered_dir = repo_root / "data" / "processed" / "filtered_images" / args.dataset
        ds = get_dataset(args.dataset, root_dir=filtered_dir if filtered_dir.exists() else None)
        train_pool, eval_samples = ds.stratified_split(train_ratio=0.50, random_seed=42)

        clip_detector = CLIPLinearProbeDetector(c_param=1.0, random_seed=42)
        clip_detector.fit(train_pool, train_split=0.20)

        vlm_detector = (
            MockVLMDetector(model_name="mock-vlm", paradigm=args.paradigm)
            if args.mock
            else GeminiVLMDetector(model_name=args.model, paradigm=args.paradigm)
        )

        # Pick representative glitched frame(s) so both Stage 1 (CLIP) and Stage 2 (VLM) execute
        chosen = [s for s in eval_samples if s.is_glitched][: max(1, args.samples)]
        if not chosen:
            chosen = eval_samples[: max(1, args.samples)]

        fsm = VisualQAOracleFSM(min_alert_confidence=0.75)
        for sample in chosen:
            run_start_ms = int(time.time() * 1000) - 1000
            terminal, history = fsm.process_sample(
                sample,
                detector=clip_detector,
                clip_clean_threshold=0.95,
                vlm_detector=vlm_detector,
            )
            trace_id = get_last_trace_id()
            run_end_ms = int(time.time() * 1000) + 1000
            print(f"Sample       : {sample.sample_id} -> {terminal.value} ({len(history)} steps)")
            print(f"Trace ID     : {trace_id}", flush=True)

            flush_traces()
            trace = mlflow.get_trace(trace_id) if trace_id else None
            if trace is None:
                traces = mlflow.search_traces(
                    locations=[str(args.experiment_id)],
                    filter_string=(
                        f"trace.timestamp_ms >= {run_start_ms} "
                        f"AND trace.timestamp_ms <= {run_end_ms}"
                    ),
                    max_results=1,
                    return_type="list",
                    include_spans=True,
                )
                trace = traces[0] if traces else None

            assert trace is not None, "Persisted MLflow trace readback returned None"
            assert run_start_ms <= trace.info.request_time <= run_end_ms
            assert trace.data.spans, "No spans captured in persisted MLflow trace"

            span_summary = ", ".join(f"{s.name}({s.span_type})" for s in trace.data.spans)
            print(f"Tracking URI : {tracking_uri}")
            print(f"Experiment   : {trace.info.experiment_id}")
            print(f"Spans        : {span_summary}")
            print(
                f"GenAI UI URL : http://127.0.0.1:5000/#/experiments/{trace.info.experiment_id}"
                f"/traces?selectedTraceId={trace.info.trace_id}"
            )
    finally:
        disable_mlflow_tracing()


if __name__ == "__main__":
    main()
