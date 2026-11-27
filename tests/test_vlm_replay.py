"""Tests for SavedEvalReplayDetector zero-key replay and .gitignore tracking rules."""

import json
from pathlib import Path

from spot_the_glitch.analysis.taxonomy import GlitchCategory
from spot_the_glitch.datasets.base import GlitchSample
from spot_the_glitch.evaluation.evaluator import BenchmarkEvaluator
from spot_the_glitch.models.vlm_replay import SavedEvalReplayDetector

REPO_ROOT = Path(__file__).resolve().parent.parent


def _write_eval_artifact(
    output_dir: Path,
    model_name: str,
    paradigm: str,
    predictions: list[dict],
    artifact_version: str = "v1.3.0",
    run_tag: str | None = None,
) -> Path:
    safe_model = model_name.replace("/", "_")
    tag_prefix = f"{run_tag}_" if run_tag else ""
    out_path = output_dir / f"eval_{artifact_version}_{tag_prefix}{safe_model}_{paradigm}.json"
    out_path.write_text(
        json.dumps(
            {
                "artifact_version": artifact_version,
                "model": model_name,
                "paradigm": paradigm,
                "predictions": predictions,
            }
        ),
        encoding="utf-8",
    )
    return out_path


def test_saved_eval_replay_detector_replays_predictions_and_tokens(tmp_path: Path) -> None:
    """SavedEvalReplayDetector replays exact predictions, tokens, and run_tag artifacts."""
    sample = GlitchSample(
        sample_id="s1",
        image_path=tmp_path / "img1.png",
        is_glitched=True,
        glitch_type=GlitchCategory.CLIPPING,
    )
    _write_eval_artifact(
        tmp_path,
        model_name="claude-3-5-sonnet-latest",
        paradigm="zero-shot",
        predictions=[
            {
                "sample_id": "s1",
                "image_path": str(sample.image_path),
                "is_glitched": True,
                "confidence": 0.92,
                "predicted_type": "clipping",
                "explanation": "Avatar clips through wall.",
                "latency_ms": 1234.5,
                "prompt_tokens": 900,
                "completion_tokens": 55,
                "metadata": {"source": "teammate"},
            }
        ],
    )

    assert SavedEvalReplayDetector.has_saved_artifacts(
        "claude-3-5-sonnet-latest", tmp_path, artifact_version="v1.3.0"
    )
    assert not SavedEvalReplayDetector.has_saved_artifacts(
        "nonexistent-model", tmp_path, artifact_version="v1.3.0"
    )

    detector = SavedEvalReplayDetector(
        model_name="claude-3-5-sonnet-latest",
        output_dir=tmp_path,
        artifact_version="v1.3.0",
    )
    assert detector.has_artifact("zero-shot")
    assert not detector.has_artifact("conservative")

    result = detector.predict(sample)
    assert result.is_glitched is True
    assert result.confidence == 0.92
    assert result.predicted_type == GlitchCategory.CLIPPING
    assert result.prompt_tokens == 900
    assert result.completion_tokens == 55
    assert result.metadata["source"] == "teammate"


def test_evaluator_with_saved_replay_handles_run_tag_and_preserves_artifact(tmp_path: Path) -> None:
    """BenchmarkEvaluator propagates run_tag to replay detector without overwriting JSON/ckpts."""
    sample = GlitchSample(
        sample_id="gb_1",
        image_path=tmp_path / "gb_1.png",
        is_glitched=True,
        glitch_type=GlitchCategory.TEXTURE,
    )
    artifact = _write_eval_artifact(
        tmp_path,
        model_name="claude-3-5-sonnet-latest",
        paradigm="few-shot",
        run_tag="glitchbench",
        predictions=[
            {
                "sample_id": "gb_1",
                "is_glitched": True,
                "confidence": 0.88,
                "predicted_type": "texture",
                "explanation": "Missing magenta texture.",
                "latency_ms": 800.0,
                "prompt_tokens": 1000,
                "completion_tokens": 60,
                "metadata": {},
            }
        ],
    )
    original_bytes = artifact.read_bytes()

    detector = SavedEvalReplayDetector(
        model_name="claude-3-5-sonnet-latest",
        output_dir=tmp_path,
        artifact_version="v1.3.0",
    )
    assert detector.has_artifact("few-shot", run_tag="glitchbench")

    evaluator = BenchmarkEvaluator(detector=detector, output_dir=tmp_path, artifact_version="1.3.0")
    res = evaluator.evaluate(
        [sample],
        paradigm="few-shot",
        resume=True,
        run_tag="glitchbench",
        print_summary=False,
        verbose=False,
    )

    assert res["accuracy"] == 1.0
    assert res["total_prompt_tokens"] == 1000
    assert res["total_completion_tokens"] == 60
    assert res["total_cost_usd"] > 0.0
    assert artifact.read_bytes() == original_bytes
    assert not list(tmp_path.glob(".ckpt_*.jsonl"))


def test_gitignore_tracks_checkpoints_and_eval_jsons_but_ignores_mocks() -> None:
    """Verify .gitignore allows sharing all checkpoints & eval JSONs while excluding mock runs."""
    gitignore_text = (REPO_ROOT / ".gitignore").read_text(encoding="utf-8")
    assert "!outputs/.ckpt_v*.jsonl" in gitignore_text
    assert "!outputs/eval_v*.json" in gitignore_text
    assert "outputs/*mock-vlm*" in gitignore_text


def test_saved_eval_replay_loads_teammate_ckpt_jsonl_across_machines(tmp_path: Path) -> None:
    """SavedEvalReplayDetector loads teammate .ckpt_v*.jsonl with different image_path and writes eval JSON."""
    ckpt = tmp_path / ".ckpt_v1.3.0_claude-sonnet-5-5_zero-shot.jsonl"
    ckpt.write_text(
        json.dumps(
            {
                "sample_id": "cross-machine-1",
                "image_path": "C:/Users/chris/data/img1.png",
                "is_glitched": False,
                "confidence": 0.85,
                "predicted_type": "clean",
                "explanation": "Normal gameplay.",
                "latency_ms": 1500.0,
                "prompt_tokens": 907,
                "completion_tokens": 231,
                "metadata": {"parse_failed": False},
            }
        )
        + "\n",
        encoding="utf-8",
    )
    sample = GlitchSample(
        sample_id="cross-machine-1",
        image_path=tmp_path / "local_mac_path.png",
        is_glitched=False,
        glitch_type=GlitchCategory.CLEAN,
    )

    assert SavedEvalReplayDetector.has_saved_artifacts(
        "claude-sonnet-5-5", tmp_path, artifact_version="v1.3.0"
    )
    detector = SavedEvalReplayDetector(
        model_name="claude-sonnet-5-5",
        output_dir=tmp_path,
        artifact_version="v1.3.0",
    )
    evaluator = BenchmarkEvaluator(detector=detector, output_dir=tmp_path, artifact_version="1.3.0")
    res = evaluator.evaluate(
        [sample], paradigm="zero-shot", resume=True, print_summary=False, verbose=False
    )

    assert res["accuracy"] == 1.0
    assert res["total_prompt_tokens"] == 907
    assert res["total_completion_tokens"] == 231
    assert (tmp_path / "eval_v1.3.0_claude-sonnet-5-5_zero-shot.json").exists()
    assert len(ckpt.read_text(encoding="utf-8").splitlines()) == 1
