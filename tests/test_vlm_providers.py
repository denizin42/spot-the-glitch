"""Unit tests for multi-provider VLM detectors (OpenAI, Anthropic Claude, Google Gemini)."""

import pytest

from spot_the_glitch.datasets.synthetic_fixtures import generate_sample_fixtures
from spot_the_glitch.evaluation.cost_tracker import CostTracker
from spot_the_glitch.models import (
    ClaudeVLMDetector,
    GeminiVLMDetector,
    OpenAIVLMDetector,
    get_detector,
)


def test_get_detector_supports_gemini_openai_and_claude():
    """Verify factory instantiates Gemini, OpenAI, and Claude VLM detectors."""
    gemini = get_detector("gemini-2.5-flash", paradigm="zero-shot")
    openai_det = get_detector("gpt-4o", paradigm="few-shot")
    claude_det = get_detector("claude-3-5-sonnet", paradigm="reference")

    assert isinstance(gemini, GeminiVLMDetector)
    assert isinstance(openai_det, OpenAIVLMDetector)
    assert isinstance(claude_det, ClaudeVLMDetector)
    assert claude_det.paradigm == "reference"


def test_claude_and_openai_missing_api_key_raises_clean_error(tmp_path):
    """Verify Claude and OpenAI detectors raise clear RuntimeError when API key is missing."""
    samples = generate_sample_fixtures(tmp_path)
    sample = samples[0]

    claude_det = ClaudeVLMDetector(model_name="claude-3-5-sonnet", api_key="")
    claude_det.api_key = None
    with pytest.raises(RuntimeError, match="Anthropic API key not configured"):
        claude_det.predict(sample)

    openai_det = OpenAIVLMDetector(model_name="gpt-4o-mini", api_key="")
    openai_det.api_key = None
    with pytest.raises(RuntimeError, match="OpenAI API key not configured"):
        openai_det.predict(sample)


def test_cost_tracker_supports_claude_openai_and_gemini_pricing():
    """Verify CostTracker includes pricing schedules for Claude, OpenAI, and Gemini models."""
    for model_name in [
        "gemini-2.5-flash",
        "gpt-4o",
        "gpt-4o-mini",
        "claude-3-5-sonnet",
        "claude-3-5-sonnet-latest",
        "claude-3-5-haiku",
    ]:
        tracker = CostTracker(model_name=model_name)
        cost = tracker.record_inference(prompt_tokens=1000, completion_tokens=200, image_count=1)
        assert cost > 0.0
