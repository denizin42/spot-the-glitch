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


def test_cost_tracker_gemini_3x_pricing():
    t38 = CostTracker(model_name="gemini-3.8-flash")
    assert t38.pricing.model_name == "gemini-3.8-flash"
    assert abs(t38.record_inference(prompt_tokens=1_000_000, completion_tokens=0) - 0.75) < 1e-6
    assert abs(t38.record_inference(prompt_tokens=0, completion_tokens=1_000_000) - 3.75) < 1e-6

    t35 = CostTracker(model_name="gemini-3.5-flash-lite")
    assert t35.pricing.model_name == "gemini-3.5-flash-lite"
    assert abs(t35.record_inference(prompt_tokens=1_000_000, completion_tokens=0) - 0.30) < 1e-6
    assert abs(t35.record_inference(prompt_tokens=0, completion_tokens=1_000_000) - 2.50) < 1e-6

    t31 = CostTracker(model_name="gemini-3.1-flash-lite")
    assert t31.pricing.model_name == "gemini-3.1-flash-lite"
    assert abs(t31.record_inference(prompt_tokens=1_000_000, completion_tokens=0) - 0.25) < 1e-6
    assert abs(t31.record_inference(prompt_tokens=0, completion_tokens=1_000_000) - 1.50) < 1e-6

    t4h = CostTracker(model_name="gemini-4-hydrogen")
    assert t4h.pricing.model_name == "gemini-4-hydrogen"
    assert abs(t4h.record_inference(prompt_tokens=1_000_000, completion_tokens=0) - 1.50) < 1e-6
    assert abs(t4h.record_inference(prompt_tokens=0, completion_tokens=1_000_000) - 7.50) < 1e-6


def test_cost_tracker_openai_gpt6_and_modern_pricing():
    t6 = CostTracker(model_name="gpt-6-luna")
    assert t6.pricing.model_name == "gpt-6-luna"
    assert abs(t6.record_inference(prompt_tokens=1_000_000, completion_tokens=0) - 0.10) < 1e-6
    assert abs(t6.record_inference(prompt_tokens=0, completion_tokens=1_000_000) - 0.50) < 1e-6

    t5 = CostTracker(model_name="gpt-5-mini")
    assert t5.pricing.model_name == "gpt-5-mini"
    assert abs(t5.record_inference(prompt_tokens=1_000_000, completion_tokens=0) - 0.25) < 1e-6
    assert abs(t5.record_inference(prompt_tokens=0, completion_tokens=1_000_000) - 2.00) < 1e-6

    t41 = CostTracker(model_name="gpt-4.1-mini")
    assert t41.pricing.model_name == "gpt-4.1-mini"
    assert abs(t41.record_inference(prompt_tokens=1_000_000, completion_tokens=0) - 0.40) < 1e-6
    assert abs(t41.record_inference(prompt_tokens=0, completion_tokens=1_000_000) - 1.60) < 1e-6


def test_evaluator_concurrent_workers_preserve_order(tmp_path):
    ds = get_dataset("sample")
    detector = MockVLMDetector(model_name="mock-vlm")
    evaluator = BenchmarkEvaluator(detector=detector, output_dir=tmp_path)

    seq_res = evaluator.evaluate(ds.samples, paradigm="zero-shot", verbose=False, max_workers=1)
    par_res = evaluator.evaluate(ds.samples, paradigm="zero-shot", verbose=False, max_workers=4)

    assert [p["sample_id"] for p in par_res["predictions"]] == [s.sample_id for s in ds.samples]
    assert par_res["accuracy"] == seq_res["accuracy"]
    assert par_res["total_images"] == len(ds)


def test_evaluator_checkpoint_resume_preserves_full_run_cost(tmp_path):
    """Verify resumed runs combine checkpointed + new spend identically to uninterrupted runs."""
    ds = get_dataset("sample")
    samples = ds.samples
    det = MockVLMDetector(model_name="gpt-6-luna")

    full_dir = tmp_path / "full"
    full_eval = BenchmarkEvaluator(
        detector=det, cost_tracker=CostTracker("gpt-6-luna"), output_dir=full_dir
    )
    full_res = full_eval.evaluate(samples, paradigm="zero-shot", resume=False, verbose=False)

    resumed_dir = tmp_path / "resumed"
    ev_part1 = BenchmarkEvaluator(
        detector=det, cost_tracker=CostTracker("gpt-6-luna"), output_dir=resumed_dir
    )
    ev_part1.evaluate(samples[:2], paradigm="zero-shot", resume=True, verbose=False)

    ev_part2 = BenchmarkEvaluator(
        detector=det, cost_tracker=CostTracker("gpt-6-luna"), output_dir=resumed_dir
    )
    resumed_res = ev_part2.evaluate(samples, paradigm="zero-shot", resume=True, verbose=False)

    assert resumed_res["total_images"] == full_res["total_images"] == len(samples)
    assert abs(resumed_res["total_cost_usd"] - full_res["total_cost_usd"]) < 1e-9
    assert abs(resumed_res["cost_per_image_usd"] - full_res["cost_per_image_usd"]) < 1e-9


def test_evaluator_checkpoint_isolates_overlapping_sample_ids_across_datasets(tmp_path):
    """Verify overlapping sample_ids from different image paths do not reuse wrong checkpoints."""
    from dataclasses import replace

    ds = get_dataset("sample")
    sample_a = replace(ds.samples[0], sample_id="shared_001")
    sample_b = replace(ds.samples[1], sample_id="shared_001")
    assert sample_a.image_path != sample_b.image_path

    calls = []

    class TrackingDetector(MockVLMDetector):
        def predict(self, sample):
            calls.append((str(sample.image_path), sample.sample_id))
            return super().predict(sample)

    det = TrackingDetector(model_name="mock-vlm")
    ev = BenchmarkEvaluator(detector=det, output_dir=tmp_path)
    ev.evaluate([sample_a], paradigm="zero-shot", resume=True, verbose=False)
    ev.evaluate([sample_b], paradigm="zero-shot", resume=True, verbose=False)

    assert calls == [(str(sample_a.image_path), "shared_001"), (str(sample_b.image_path), "shared_001")]


def test_evaluator_checkpoint_resume_skips_completed_samples(tmp_path):
    ds = get_dataset("sample")
    calls = []

    class CountingDetector(MockVLMDetector):
        def predict(self, sample):
            calls.append(sample.sample_id)
            return super().predict(sample)

    detector = CountingDetector(model_name="mock-vlm")
    evaluator = BenchmarkEvaluator(detector=detector, output_dir=tmp_path)

    # First run evaluates only the first 3 samples with checkpointing enabled
    evaluator.evaluate(ds.samples[:3], paradigm="zero-shot", verbose=False, resume=True)
    assert len(calls) == 3

    # Second run on full dataset resumes from checkpoint and only predicts remaining samples
    full_res = evaluator.evaluate(ds.samples, paradigm="zero-shot", verbose=False, resume=True)
    assert len(calls) == len(ds)
    assert [p["sample_id"] for p in full_res["predictions"]] == [s.sample_id for s in ds.samples]
    assert full_res["total_images"] == len(ds)


def test_evaluator_run_tag_isolates_output_and_checkpoint_files(tmp_path):
    ds = get_dataset("sample")
    detector = MockVLMDetector(model_name="mock-vlm")
    evaluator = BenchmarkEvaluator(detector=detector, output_dir=tmp_path)

    evaluator.evaluate(ds.samples, paradigm="zero-shot", verbose=False, resume=True)
    evaluator.evaluate(
        ds.samples, paradigm="zero-shot", verbose=False, resume=True, run_tag="glitchbench"
    )

    eval_files = sorted(p.name for p in tmp_path.glob("eval_*.json"))
    ckpt_files = sorted(p.name for p in tmp_path.glob(".ckpt_*.jsonl"))
    assert len(eval_files) == 2
    assert any("glitchbench" in f for f in eval_files)
    assert len(ckpt_files) == 2
    assert any("glitchbench" in f for f in ckpt_files)


def test_evaluator_print_summary_false_suppresses_ascii_box(tmp_path, capsys):
    ds = get_dataset("sample")
    detector = MockVLMDetector(model_name="mock-vlm")
    evaluator = BenchmarkEvaluator(detector=detector, output_dir=tmp_path)

    res = evaluator.evaluate(
        ds.samples, paradigm="zero-shot", verbose=True, print_summary=False
    )
    captured = capsys.readouterr().out
    assert "Benchmark Results" not in captured
    assert "[Taxonomy Failure Breakdown]" not in captured
    assert res["dataset_samples"] == len(ds)
