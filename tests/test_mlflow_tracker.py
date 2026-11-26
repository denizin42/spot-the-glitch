"""Tests for optional local MLflow experiment tracking integration."""

import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Dict, List

import pytest

from spot_the_glitch.datasets.registry import get_dataset
from spot_the_glitch.evaluation import mlflow_tracker
from spot_the_glitch.evaluation.evaluator import BenchmarkEvaluator
from spot_the_glitch.evaluation.mlflow_tracker import MLflowExperimentTracker
from spot_the_glitch.models.vlm_mock import MockVLMDetector


class _FakeMLflowRun:
    def __init__(self, run_id: str, run_name: str, store: Dict[str, Any]):
        self.info = SimpleNamespace(run_id=run_id, run_name=run_name)
        self._store = store

    def __enter__(self) -> "_FakeMLflowRun":
        self._store["active"] = self.info.run_id
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self._store["active"] = None


class _FakeMLflowModule:
    """In-memory MLflow API stub for optional-SDK CI test parity."""

    def __init__(self) -> None:
        self.tracking_uri: str = ""
        self.experiment_name: str = ""
        self.runs: List[Dict[str, Any]] = []
        self._state: Dict[str, Any] = {"active": None}

    def set_tracking_uri(self, uri: str) -> None:
        self.tracking_uri = uri

    def set_experiment(self, name: str) -> None:
        self.experiment_name = name

    def start_run(self, run_name: str = "") -> _FakeMLflowRun:
        run_id = f"stub-run-{len(self.runs) + 1}"
        record = {
            "run_id": run_id,
            "run_name": run_name,
            "params": {},
            "metrics": {},
            "tags": {},
            "artifacts": [],
        }
        self.runs.append(record)
        return _FakeMLflowRun(run_id, run_name, self._state)

    def _current(self) -> Dict[str, Any]:
        return self.runs[-1]

    def log_params(self, params: Dict[str, Any]) -> None:
        self._current()["params"].update(params)

    def log_metrics(self, metrics: Dict[str, float]) -> None:
        self._current()["metrics"].update(metrics)

    def set_tags(self, tags: Dict[str, Any]) -> None:
        self._current()["tags"].update(tags)

    def log_artifact(self, local_path: str) -> None:
        self._current()["artifacts"].append(str(local_path))

    def search_runs(
        self,
        experiment_names: List[str],
        filter_string: str = "",
        output_format: str = "list",
    ) -> List[Any]:
        del experiment_names, output_format
        matched = []
        for r in self.runs:
            if not filter_string:
                matched.append(SimpleNamespace(info=SimpleNamespace(run_id=r["run_id"])))
            else:
                # Match tags.source_artifact_file = '<value>'
                for k, v in r["tags"].items():
                    if f"tags.{k} = '{v}'" == filter_string:
                        matched.append(SimpleNamespace(info=SimpleNamespace(run_id=r["run_id"])))
                        break
        return matched


def _sample_eval_payload() -> Dict[str, Any]:
    return {
        "artifact_version": "v1.1.0",
        "model": "clip-linear-probe(openai/clip-vit-base-patch32)",
        "paradigm": "linear-probe-50%",
        "dataset_samples": 150,
        "accuracy": 0.7333,
        "false_positive_rate": 0.3521,
        "false_negative_rate": 0.1899,
        "precision": 0.7191,
        "recall": 0.8101,
        "specificity": 0.6479,
        "f1": 0.7619,
        "tp": 64,
        "fp": 25,
        "tn": 46,
        "fn": 15,
        "total_images": 150,
        "total_prompt_tokens": 0,
        "total_completion_tokens": 0,
        "total_cost_usd": 0.00075,
        "cost_per_image_usd": 0.000005,
        "taxonomy_breakdown": {
            "clipping": {"total": 21, "recall": 0.8571},
            "animation_pose": {"total": 21, "recall": 0.5714},
            "texture": {"total": 0, "recall": 0.0},
        },
    }


def test_mlflow_tracker_missing_sdk_raises_clear_error(monkeypatch):
    monkeypatch.setattr(mlflow_tracker, "_mlflow", None)
    tracker = MLflowExperimentTracker(enabled=True)
    with pytest.raises(RuntimeError, match="pip install mlflow"):
        tracker.log_evaluation_result(_sample_eval_payload())


def test_mlflow_tracker_disabled_is_noop_without_sdk(monkeypatch):
    monkeypatch.setattr(mlflow_tracker, "_mlflow", None)
    tracker = MLflowExperimentTracker(enabled=False)
    assert tracker.log_evaluation_result(_sample_eval_payload()) is None


def test_mlflow_tracker_logs_params_metrics_taxonomy_and_artifacts_with_stub(monkeypatch, tmp_path):
    monkeypatch.setattr(mlflow_tracker, "_mlflow", None)
    stub = _FakeMLflowModule()
    artifact_file = tmp_path / "eval_v1.1.0_test.json"
    artifact_file.write_text("{}", encoding="utf-8")

    tracker = MLflowExperimentTracker(
        experiment_name="spot-the-glitch-test",
        tracking_uri=f"sqlite:///{tmp_path / 'mlflow.db'}",
        client_module=stub,
    )
    run_id = tracker.log_evaluation_result(
        _sample_eval_payload(),
        run_tag="videogameqa",
        artifact_paths=[artifact_file, tmp_path / "missing.png"],
        extra_params={"clip_split": 0.50},
    )

    assert run_id == "stub-run-1"
    assert stub.experiment_name == "spot-the-glitch-test"
    rec = stub.runs[0]
    assert rec["run_name"] == "v1.1.0_videogameqa_CLIP_ViT-B_32_linear-probe-50%"
    assert rec["params"]["paradigm"] == "linear-probe-50%"
    assert rec["params"]["clip_split"] == "0.5"
    assert rec["metrics"]["accuracy_pct"] == pytest.approx(73.33, rel=1e-3)
    assert rec["metrics"]["cost_per_1k_images_usd"] == pytest.approx(0.005, rel=1e-4)
    assert rec["metrics"]["meets_5pct_fpr"] == 0.0
    assert rec["metrics"]["recall_pct_clipping"] == pytest.approx(85.71, rel=1e-3)
    assert rec["metrics"]["recall_pct_animation_pose"] == pytest.approx(57.14, rel=1e-3)
    assert "recall_pct_texture" not in rec["metrics"]  # total == 0 skipped
    assert rec["metrics"]["macro_category_recall_pct"] == pytest.approx(71.425, rel=1e-3)
    assert rec["artifacts"] == [str(artifact_file)]


def test_evaluator_optional_mlflow_tracker_hook(monkeypatch, tmp_path):
    monkeypatch.setattr(mlflow_tracker, "_mlflow", None)
    stub = _FakeMLflowModule()
    tracker = MLflowExperimentTracker(
        experiment_name="spot-the-glitch-eval",
        tracking_uri=f"sqlite:///{tmp_path / 'mlflow.db'}",
        client_module=stub,
    )

    ds = get_dataset("sample")
    evaluator = BenchmarkEvaluator(
        detector=MockVLMDetector(model_name="mock-vlm"),
        output_dir=tmp_path,
        mlflow_tracker=tracker,
    )
    res = evaluator.evaluate(
        ds.samples, paradigm="zero-shot", verbose=False, run_tag="sample", print_summary=False
    )

    assert res["mlflow_run_id"] == "stub-run-1"
    assert len(stub.runs) == 1
    assert stub.runs[0]["tags"]["run_tag"] == "sample"
    assert len(stub.runs[0]["artifacts"]) == 1
    assert Path(stub.runs[0]["artifacts"][0]).exists()


def test_mlflow_tracker_sync_outputs_dir_is_idempotent(monkeypatch, tmp_path):
    monkeypatch.setattr(mlflow_tracker, "_mlflow", None)
    stub = _FakeMLflowModule()
    outputs_dir = tmp_path / "outputs"
    figures_dir = tmp_path / "figures"
    tables_dir = tmp_path / "tables"
    outputs_dir.mkdir()
    figures_dir.mkdir()
    tables_dir.mkdir()

    p1 = _sample_eval_payload()
    p1["model"] = "gemini-2.5-flash-lite"
    p1["paradigm"] = "zero-shot"
    p1["false_positive_rate"] = 0.014
    (outputs_dir / "eval_v1.1.0_gemini-2.5-flash-lite_zero-shot.json").write_text(
        json.dumps(p1), encoding="utf-8"
    )
    (outputs_dir / "eval_v1.1.0_glitchbench_gemini-2.5-flash-lite_zero-shot.json").write_text(
        json.dumps(p1), encoding="utf-8"
    )
    (figures_dir / "v1.1.0_rq2_model_comparison.png").write_bytes(b"png")
    (tables_dir / "v1.1.0_uise_benchmark_table.tex").write_text("% tex", encoding="utf-8")

    tracker = MLflowExperimentTracker(
        experiment_name="spot-the-glitch-sync",
        tracking_uri=f"sqlite:///{tmp_path / 'mlflow.db'}",
        client_module=stub,
    )

    first = tracker.sync_outputs_dir(
        outputs_dir=outputs_dir,
        figures_dir=figures_dir,
        tables_dir=tables_dir,
        version_filter="v1.1.0",
    )
    second = tracker.sync_outputs_dir(
        outputs_dir=outputs_dir,
        figures_dir=figures_dir,
        tables_dir=tables_dir,
        version_filter="v1.1.0",
    )

    assert len(first) == 2
    assert all(r["status"] == "logged" for r in first)
    assert len(stub.runs) == 2
    assert any(r["tags"]["run_tag"] == "glitchbench" for r in stub.runs)
    assert stub.runs[0]["metrics"]["meets_5pct_fpr"] == 1.0
    assert len(second) == 2
    assert all(r["status"] == "skipped_duplicate" for r in second)
    assert len(stub.runs) == 2


def test_mlflow_tracker_real_sqlite_roundtrip(tmp_path):
    mlflow_mod = pytest.importorskip("mlflow")
    db_path = tmp_path / "mlflow.db"
    tracker = MLflowExperimentTracker(
        experiment_name="spot-the-glitch-sqlite-test",
        tracking_uri=f"sqlite:///{db_path}",
    )
    run_id = tracker.log_evaluation_result(_sample_eval_payload(), run_tag="videogameqa")
    assert run_id is not None
    assert db_path.exists()

    runs_df = mlflow_mod.search_runs(experiment_names=["spot-the-glitch-sqlite-test"])
    assert len(runs_df) == 1
    assert runs_df.loc[0, "metrics.accuracy_pct"] == pytest.approx(73.33, rel=1e-3)
