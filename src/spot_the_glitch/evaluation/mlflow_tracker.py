"""Optional local MLflow experiment tracker for Spot the Glitch benchmarks."""

import json
import os
import re
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Union

os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")

try:
    import mlflow as _mlflow  # type: ignore[import-not-found]
except ImportError:  # pragma: no cover - verified via monkeypatch in CI
    _mlflow = None

from spot_the_glitch.analysis.visualizer import _short_model_label

_SCALAR_METRIC_KEYS: Sequence[str] = (
    "accuracy",
    "false_positive_rate",
    "false_negative_rate",
    "precision",
    "recall",
    "specificity",
    "f1",
    "tp",
    "fp",
    "tn",
    "fn",
    "total_images",
    "total_prompt_tokens",
    "total_completion_tokens",
    "total_cost_usd",
    "cost_per_image_usd",
)


def _default_tracking_uri() -> str:
    """Resolve MLflow tracking URI, defaulting to a local SQLite store in mlruns/."""
    env_uri = os.getenv("MLFLOW_TRACKING_URI", "").strip()
    if env_uri:
        return env_uri
    mlruns_dir = Path("mlruns").resolve()
    mlruns_dir.mkdir(parents=True, exist_ok=True)
    return f"sqlite:///{mlruns_dir / 'mlflow.db'}"


def _ensure_sqlite_parent(tracking_uri: str) -> None:
    """Create parent directory for local sqlite:/// tracking URIs if needed."""
    prefix = "sqlite:///"
    if tracking_uri.startswith(prefix):
        db_path = Path(tracking_uri[len(prefix) :])
        if db_path.parent:
            db_path.parent.mkdir(parents=True, exist_ok=True)


def _sanitize_run_token(value: str) -> str:
    """Normalize a label into a compact, readable MLflow run-name segment."""
    return re.sub(r"[\s/]+", "_", value.strip())


def _infer_run_tag_from_filename(
    json_path: Path, artifact_version: str, model: str, paradigm: str
) -> Optional[str]:
    """Infer optional run_tag from eval_<ver>_[<run_tag>_]<model>_<paradigm>.json."""
    stem = json_path.stem
    prefix = f"eval_{artifact_version}_"
    safe_model = model.replace("/", "_")
    suffix = f"_{safe_model}_{paradigm}"
    if stem.startswith(prefix) and stem.endswith(suffix):
        middle = stem[len(prefix) : len(stem) - len(suffix)]
        if middle:
            return middle.rstrip("_")
    return None


class MLflowExperimentTracker:
    """Logs benchmark parameters, metrics, taxonomy recalls, and artifacts to MLflow.

    Uses an optional import so minimal CI runners without `mlflow` continue to pass
    unit tests via stub injection (`client_module`).
    """

    def __init__(
        self,
        experiment_name: Optional[str] = None,
        tracking_uri: Optional[str] = None,
        enabled: bool = True,
        client_module: Optional[Any] = None,
    ):
        self.experiment_name = (
            experiment_name
            or os.getenv("MLFLOW_EXPERIMENT_NAME", "").strip()
            or "spot-the-glitch"
        )
        self.tracking_uri = tracking_uri or _default_tracking_uri()
        self.enabled = enabled
        self._client_module = client_module

    def _require_mlflow(self) -> Any:
        """Return injected stub or imported mlflow module, raising clearly if missing."""
        if self._client_module is not None:
            return self._client_module
        if _mlflow is None:
            raise RuntimeError(
                "MLflow SDK is not installed. Run: pip install mlflow "
                "(or pip install -e '.[tracking]')."
            )
        return _mlflow

    def _configure(self, mlf: Any) -> None:
        _ensure_sqlite_parent(self.tracking_uri)
        mlf.set_tracking_uri(self.tracking_uri)
        mlf.set_experiment(self.experiment_name)

    def _build_metrics(self, results: Dict[str, Any]) -> Dict[str, float]:
        metrics: Dict[str, float] = {}
        for key in _SCALAR_METRIC_KEYS:
            val = results.get(key)
            if isinstance(val, (int, float)) and not isinstance(val, bool):
                metrics[key] = float(val)

        if "accuracy" in metrics:
            metrics["accuracy_pct"] = round(metrics["accuracy"] * 100.0, 4)
        if "false_positive_rate" in metrics:
            metrics["fpr_pct"] = round(metrics["false_positive_rate"] * 100.0, 4)
            metrics["meets_5pct_fpr"] = 1.0 if metrics["false_positive_rate"] < 0.05 else 0.0
        if "cost_per_image_usd" in metrics:
            metrics["cost_per_1k_images_usd"] = round(metrics["cost_per_image_usd"] * 1000.0, 6)

        taxonomy = results.get("taxonomy_breakdown")
        if isinstance(taxonomy, dict):
            cat_recalls_pct: List[float] = []
            for cat_key, stats in taxonomy.items():
                if not isinstance(stats, dict):
                    continue
                total = int(stats.get("total", 0))
                if total <= 0:
                    continue
                rec = float(stats.get("recall", 0.0))
                rec_pct = round(rec * 100.0, 4)
                metrics[f"recall_{cat_key}"] = rec
                metrics[f"recall_pct_{cat_key}"] = rec_pct
                cat_recalls_pct.append(rec_pct)
            if cat_recalls_pct:
                metrics["macro_category_recall_pct"] = round(
                    sum(cat_recalls_pct) / len(cat_recalls_pct), 4
                )

        return metrics

    def log_evaluation_result(
        self,
        results: Dict[str, Any],
        run_tag: Optional[str] = None,
        artifact_paths: Optional[Sequence[Union[str, Path]]] = None,
        extra_params: Optional[Dict[str, Any]] = None,
        extra_tags: Optional[Dict[str, str]] = None,
    ) -> Optional[str]:
        """Log a single benchmark evaluation dictionary into MLflow and return its run_id."""
        if not self.enabled:
            return None

        mlf = self._require_mlflow()
        self._configure(mlf)

        artifact_ver = str(results.get("artifact_version", "v0.0.0"))
        model_raw = str(results.get("model", "unknown"))
        model_short = _short_model_label(model_raw)
        paradigm = str(results.get("paradigm", "zero-shot"))
        tag_part = f"{_sanitize_run_token(run_tag)}_" if run_tag else ""
        run_name = (
            f"{artifact_ver}_{tag_part}"
            f"{_sanitize_run_token(model_short)}_{_sanitize_run_token(paradigm)}"
        )

        params: Dict[str, str] = {
            "artifact_version": artifact_ver,
            "model": model_short,
            "model_raw": model_raw,
            "paradigm": paradigm,
            "run_tag": run_tag or "default",
            "dataset_samples": str(results.get("dataset_samples", 0)),
        }
        if extra_params:
            for k, v in extra_params.items():
                params[str(k)] = str(v)

        tags: Dict[str, str] = {
            "artifact_version": artifact_ver,
            "model_short": model_short,
            "paradigm": paradigm,
            "run_tag": run_tag or "default",
            "dataset": run_tag or "videogameqa",
        }
        if extra_tags:
            tags.update({str(k): str(v) for k, v in extra_tags.items()})

        metrics = self._build_metrics(results)

        with mlf.start_run(run_name=run_name) as active_run:
            mlf.set_tags(tags)
            mlf.log_params(params)
            if metrics:
                mlf.log_metrics(metrics)
            if artifact_paths:
                for p in artifact_paths:
                    path_obj = Path(p)
                    if path_obj.is_file():
                        mlf.log_artifact(str(path_obj))
            return str(active_run.info.run_id)

    def _is_already_logged(self, mlf: Any, source_filename: str) -> bool:
        safe_name = source_filename.replace("'", "\\'")
        existing = mlf.search_runs(
            experiment_names=[self.experiment_name],
            filter_string=f"tags.source_artifact_file = '{safe_name}'",
            output_format="list",
        )
        return len(existing) > 0

    def sync_outputs_dir(
        self,
        outputs_dir: Union[str, Path] = "outputs",
        figures_dir: Optional[Union[str, Path]] = "reports/figures",
        tables_dir: Optional[Union[str, Path]] = "reports/tables",
        version_filter: Optional[str] = None,
        include_mock: bool = False,
    ) -> List[Dict[str, Any]]:
        """Backfill saved `outputs/eval_*.json` runs into MLflow idempotently."""
        if not self.enabled:
            return []

        mlf = self._require_mlflow()
        self._configure(mlf)

        out_path = Path(outputs_dir)
        pattern = f"eval_{version_filter}_*.json" if version_filter else "eval_*.json"
        eval_files = sorted(out_path.glob(pattern))
        summary: List[Dict[str, Any]] = []

        for json_file in eval_files:
            if not include_mock and "mock-vlm" in json_file.name:
                continue
            data = json.loads(json_file.read_text(encoding="utf-8"))
            ver = str(data.get("artifact_version", "v0.0.0"))
            model = str(data.get("model", "unknown"))
            paradigm = str(data.get("paradigm", "zero-shot"))
            run_tag = _infer_run_tag_from_filename(json_file, ver, model, paradigm)

            if self._is_already_logged(mlf, json_file.name):
                summary.append(
                    {
                        "file": json_file.name,
                        "version": ver,
                        "dataset": run_tag or "videogameqa",
                        "model": _short_model_label(model),
                        "paradigm": paradigm,
                        "status": "skipped_duplicate",
                        "run_id": None,
                    }
                )
                continue

            artifacts: List[Path] = [json_file]
            if figures_dir is not None and Path(figures_dir).is_dir():
                artifacts.extend(sorted(Path(figures_dir).glob(f"{ver}_*.png")))
            if tables_dir is not None and Path(tables_dir).is_dir():
                artifacts.extend(sorted(Path(tables_dir).glob(f"{ver}_*.tex")))

            run_id = self.log_evaluation_result(
                data,
                run_tag=run_tag,
                artifact_paths=artifacts,
                extra_tags={"source_artifact_file": json_file.name},
            )
            summary.append(
                {
                    "file": json_file.name,
                    "version": ver,
                    "dataset": run_tag or "videogameqa",
                    "model": _short_model_label(model),
                    "paradigm": paradigm,
                    "status": "logged",
                    "run_id": run_id,
                }
            )

        return summary
