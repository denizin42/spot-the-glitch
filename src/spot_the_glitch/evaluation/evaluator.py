"""End-to-end benchmark evaluation orchestrator."""

import json
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Dict, List, Optional

try:
    from tqdm import tqdm
except ImportError:

    def tqdm(iterable, *args, **kwargs):
        return iterable


from spot_the_glitch import __version__, format_semver_tag
from spot_the_glitch.analysis.error_analyzer import ErrorAnalyzer
from spot_the_glitch.analysis.taxonomy import GlitchCategory
from spot_the_glitch.analysis.visualizer import print_ascii_summary
from spot_the_glitch.datasets.base import GlitchSample
from spot_the_glitch.evaluation.cost_tracker import CostTracker
from spot_the_glitch.evaluation.metrics import calculate_metrics
from spot_the_glitch.evaluation.mlflow_tracker import MLflowExperimentTracker
from spot_the_glitch.models.base import BaseGlitchDetector


class BenchmarkEvaluator:
    """Orchestrates model execution, metric calculation, cost tracking, and failure analysis."""

    def __init__(
        self,
        detector: BaseGlitchDetector,
        cost_tracker: Optional[CostTracker] = None,
        output_dir: Optional[Path] = None,
        artifact_version: str = __version__,
        mlflow_tracker: Optional[MLflowExperimentTracker] = None,
    ):
        self.detector = detector
        self.cost_tracker = cost_tracker or CostTracker(model_name=detector.model_name)
        self.error_analyzer = ErrorAnalyzer(
            target_categories=[*GlitchCategory.benchmark_glitch_types(), GlitchCategory.OTHER]
        )
        self.output_dir = output_dir or Path("outputs")
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.artifact_version = format_semver_tag(artifact_version)
        self.mlflow_tracker = mlflow_tracker

    def evaluate(
        self,
        samples: List[GlitchSample],
        paradigm: str = "zero-shot",
        verbose: bool = True,
        max_workers: int = 1,
        resume: bool = False,
        run_tag: Optional[str] = None,
        print_summary: bool = True,
    ) -> Dict[str, Any]:
        """Run benchmark evaluation over given samples with optional concurrency & checkpointing."""
        self.cost_tracker.reset()

        if hasattr(self.detector, "paradigm"):
            self.detector.paradigm = paradigm  # type: ignore[attr-defined]
        if hasattr(self.detector, "run_tag"):
            self.detector.run_tag = run_tag  # type: ignore[attr-defined]

        is_replay = bool(getattr(self.detector, "is_replay", False))
        use_ckpt_resume = bool(resume) and not is_replay

        safe_model_name = self.detector.model_name.replace("/", "_")
        tag_prefix = f"{run_tag}_" if run_tag else ""
        ckpt_file = (
            self.output_dir
            / f".ckpt_{self.artifact_version}_{tag_prefix}{safe_model_name}_{paradigm}.jsonl"
        )
        cached_by_key: Dict[tuple, Dict[str, Any]] = {}
        if use_ckpt_resume and ckpt_file.exists():
            with open(ckpt_file, "r", encoding="utf-8") as ckpt_in:
                for line in ckpt_in:
                    stripped = line.strip()
                    if not stripped:
                        continue
                    try:
                        rec = json.loads(stripped)
                        if isinstance(rec, dict) and "sample_id" in rec:
                            img_key = rec.get("image_path")
                            cached_by_key[(img_key, str(rec["sample_id"]))] = rec
                    except json.JSONDecodeError:
                        continue

        def _lookup_cached(sample: GlitchSample) -> Optional[Dict[str, Any]]:
            exact = cached_by_key.get((str(sample.image_path), sample.sample_id))
            if exact is not None:
                return exact
            # Backwards-compatible fallback for legacy checkpoints that omitted image_path
            return cached_by_key.get((None, sample.sample_id))

        pending_samples = [s for s in samples if _lookup_cached(s) is None]
        if verbose and print_summary:
            resumed_note = (
                f" ({len(samples) - len(pending_samples)} resumed from checkpoint)"
                if resume and cached_by_key
                else ""
            )
            print(
                f"\n[Evaluator] Running {self.detector.model_name} ({paradigm}) on "
                f"{len(samples)} samples{resumed_note}..."
            )

        write_lock = threading.Lock()

        def _record_checkpoint(pred_dict: Dict[str, Any]) -> None:
            if not use_ckpt_resume:
                return
            with write_lock:
                with open(ckpt_file, "a", encoding="utf-8") as ckpt_out:
                    ckpt_out.write(json.dumps(pred_dict) + "\n")

        def _run_one(sample: GlitchSample) -> Dict[str, Any]:
            pred_dict = self.detector.predict(sample).to_dict()
            pred_dict["image_path"] = str(sample.image_path)
            _record_checkpoint(pred_dict)
            return pred_dict

        if max_workers > 1 and len(pending_samples) > 1:
            with ThreadPoolExecutor(max_workers=max_workers) as pool:
                futures = {pool.submit(_run_one, s): s for s in pending_samples}
                for fut in tqdm(
                    as_completed(futures),
                    total=len(pending_samples),
                    desc=f"Evaluating {self.detector.model_name} ({paradigm})",
                    disable=not verbose,
                ):
                    sample_done = futures[fut]
                    pred_dict = fut.result()
                    cached_by_key[(str(sample_done.image_path), str(pred_dict["sample_id"]))] = (
                        pred_dict
                    )
        else:
            for sample in tqdm(
                pending_samples,
                desc=f"Evaluating {self.detector.model_name} ({paradigm})",
                disable=not verbose,
            ):
                pred_dict = _run_one(sample)
                cached_by_key[(str(sample.image_path), str(pred_dict["sample_id"]))] = pred_dict

        pred_dicts = [_lookup_cached(s) for s in samples]
        pred_dicts = [p for p in pred_dicts if p is not None]
        for pred_dict in pred_dicts:
            self.cost_tracker.record_inference(
                prompt_tokens=int(pred_dict.get("prompt_tokens", 0)),
                completion_tokens=int(pred_dict.get("completion_tokens", 0)),
                image_count=1,
            )

        y_true = [s.is_glitched for s in samples]
        y_pred = [bool(p.get("is_glitched", False)) for p in pred_dicts]

        metrics = calculate_metrics(y_true, y_pred)
        cost_summary = self.cost_tracker.get_summary()
        failure_report = self.error_analyzer.analyze(samples, pred_dicts)
        parse_failure_count = sum(
            1 for p in pred_dicts if isinstance(p.get("metadata"), dict) and p["metadata"].get("parse_failed")
        )

        full_results = {
            "artifact_version": self.artifact_version,
            "model": self.detector.model_name,
            "paradigm": paradigm,
            "dataset_samples": len(samples),
            "parse_failure_count": parse_failure_count,
            **metrics,
            **cost_summary,
            "taxonomy_breakdown": failure_report.category_stats,
            "predictions": pred_dicts,
        }

        # Save results artifact with semantic version prefix (preserve existing JSON on replay)
        out_file = (
            self.output_dir
            / f"eval_{self.artifact_version}_{tag_prefix}{safe_model_name}_{paradigm}.json"
        )
        if not (is_replay and out_file.exists()):
            with open(out_file, "w", encoding="utf-8") as f:
                json.dump(full_results, f, indent=2)

        if self.mlflow_tracker is not None:
            run_id = self.mlflow_tracker.log_evaluation_result(
                full_results,
                run_tag=run_tag,
                artifact_paths=[out_file],
                extra_tags={"source_artifact_file": out_file.name},
            )
            if run_id is not None:
                full_results["mlflow_run_id"] = run_id

        if hasattr(self.detector, "paradigm"):
            self.detector.paradigm = paradigm  # type: ignore[attr-defined]

        if verbose and print_summary:
            print_ascii_summary(
                f"{self.detector.model_name} Benchmark Results ({self.artifact_version})",
                {
                    "Artifact Version": self.artifact_version,
                    "Accuracy": f"{metrics['accuracy'] * 100:.2f}%",
                    "False Positive Rate (FPR)": f"{metrics['false_positive_rate'] * 100:.2f}%",
                    "False Negative Rate (FNR)": f"{metrics['false_negative_rate'] * 100:.2f}%",
                    "Precision": f"{metrics['precision']:.4f}",
                    "Recall": f"{metrics['recall']:.4f}",
                    "F1 Score": f"{metrics['f1']:.4f}",
                    "Cost per Image": f"${cost_summary['cost_per_image_usd']:.6f}",
                    "Total Spent": f"${cost_summary['total_cost_usd']:.4f}",
                    "Saved Artifact": str(out_file),
                },
            )
            print("\n[Taxonomy Failure Breakdown]")
            print(failure_report.to_markdown_table())

        return full_results
