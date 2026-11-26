"""Tests for end-to-end evaluation pipeline and failure analysis."""

import tempfile
from pathlib import Path

from spot_the_glitch.datasets.registry import get_dataset
from spot_the_glitch.evaluation.cost_tracker import CostTracker
from spot_the_glitch.evaluation.evaluator import BenchmarkEvaluator
from spot_the_glitch.models.vlm_mock import MockVLMDetector


def test_evaluator_end_to_end():
    with tempfile.TemporaryDirectory() as tmpdir:
        tmp_path = Path(tmpdir)
        ds = get_dataset("sample")
        detector = MockVLMDetector(model_name="mock-vlm")
        tracker = CostTracker(model_name="mock-vlm")

        evaluator = BenchmarkEvaluator(
            detector=detector,
            cost_tracker=tracker,
            output_dir=tmp_path,
        )

        results = evaluator.evaluate(ds.samples, paradigm="zero-shot", verbose=False)

        assert "accuracy" in results
        assert "false_positive_rate" in results
        assert "taxonomy_breakdown" in results
        assert "artifact_version" in results
        assert results["artifact_version"].startswith(("v0.", "v1."))
        assert results["dataset_samples"] == len(ds)

        # Check saved JSON has semantic version in filename
        saved_files = list(tmp_path.glob("eval_v*.json"))
        assert len(saved_files) == 1
        assert results["artifact_version"] in saved_files[0].name


def test_evaluator_propagates_paradigm_to_detector(tmp_path):
    ds = get_dataset("sample")
    detector = MockVLMDetector(model_name="mock-vlm")

    zero_eval = BenchmarkEvaluator(detector=detector, output_dir=tmp_path)
    zero_res = zero_eval.evaluate(ds.samples, paradigm="zero-shot", verbose=False)

    few_eval = BenchmarkEvaluator(detector=detector, output_dir=tmp_path)
    few_res = few_eval.evaluate(ds.samples, paradigm="few-shot", verbose=False)

    ref_eval = BenchmarkEvaluator(detector=detector, output_dir=tmp_path)
    ref_res = ref_eval.evaluate(ds.samples, paradigm="reference-based", verbose=False)

    assert detector.paradigm == "reference-based"
    assert zero_res["predictions"][0]["metadata"]["paradigm"] == "zero-shot"
    assert few_res["predictions"][0]["metadata"]["paradigm"] == "few-shot"
    assert ref_res["predictions"][0]["metadata"]["paradigm"] == "reference-based"
    assert zero_res["total_prompt_tokens"] != few_res["total_prompt_tokens"]
    assert few_res["total_prompt_tokens"] != ref_res["total_prompt_tokens"]


def test_evaluator_resets_cost_tracker_and_includes_other_category(tmp_path):
    ds = get_dataset("sample")
    detector = MockVLMDetector(model_name="mock-vlm")
    evaluator = BenchmarkEvaluator(detector=detector, output_dir=tmp_path)

    first = evaluator.evaluate(ds.samples, paradigm="zero-shot", verbose=False)
    second = evaluator.evaluate(ds.samples, paradigm="few-shot", verbose=False)

    assert first["total_images"] == len(ds)
    assert second["total_images"] == len(ds)
    assert "other" in first["taxonomy_breakdown"]


def test_cost_tracker_handles_clip_prefix_and_local_image_cost():
    tracker = CostTracker(model_name="clip-linear-probe(openai/clip-vit-base-patch32)")
    cost = tracker.record_inference(prompt_tokens=0, completion_tokens=0, image_count=2)
    assert cost > 0.0
    assert tracker.pricing.model_name == "clip-linear-probe"
