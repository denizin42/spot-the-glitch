"""Unit tests for multi-provider VLM detectors (OpenAI, Anthropic Claude, Google Gemini)."""

import pytest

from spot_the_glitch.analysis.taxonomy import GlitchCategory
from spot_the_glitch.datasets.synthetic_fixtures import generate_sample_fixtures
from spot_the_glitch.evaluation.cost_tracker import CostTracker
from spot_the_glitch.models import (
    ClaudeVLMDetector,
    GeminiVLMDetector,
    OpenAIVLMDetector,
    get_detector,
)
from spot_the_glitch.models.base import build_vlm_prediction_result
from spot_the_glitch.models.prompts import parse_vlm_json_response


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
        "claude-sonnet-5-5",
        "claude-haiku-5-5",
    ]:
        tracker = CostTracker(model_name=model_name)
        cost = tracker.record_inference(prompt_tokens=1000, completion_tokens=200, image_count=1)
        assert cost > 0.0


def test_parse_vlm_json_response_strips_markdown_fences(tmp_path):
    """Verify markdown-fenced JSON from Claude/OpenAI/Gemini is parsed without false negatives."""
    fenced_response = (
        "Here is the QA analysis:\n```json\n"
        '{"is_glitched": true, "confidence": 0.94, "glitch_type": "texture", '
        '"explanation": "Magenta checkerboard missing texture"}'
        "\n```"
    )
    parsed = parse_vlm_json_response(fenced_response)
    assert parsed["is_glitched"] is True
    assert parsed["glitch_type"] == "texture"
    assert parsed["confidence"] == pytest.approx(0.94)


def test_explicit_empty_api_key_does_not_fallback_to_env(monkeypatch):
    """Verify passing api_key='' explicitly does not read environment variables."""
    monkeypatch.setenv("GEMINI_API_KEY", "env-gemini-key")
    monkeypatch.setenv("OPENAI_API_KEY", "env-openai-key")
    monkeypatch.setenv("ANTHROPIC_API_KEY", "env-claude-key")

    gemini_det = GeminiVLMDetector(api_key="")
    openai_det = OpenAIVLMDetector(api_key="")
    claude_det = ClaudeVLMDetector(api_key="")

    assert gemini_det.api_key == ""
    assert openai_det.api_key == ""
    assert claude_det.api_key == ""


def test_build_vlm_prediction_result():
    """Verify shared VLM response mapper constructs PredictionResult consistently."""
    res = build_vlm_prediction_result(
        sample_id="s_001",
        parsed={"is_glitched": True, "confidence": 0.91, "glitch_type": "ui", "reasoning": "Overlap"},
        raw_text='{"is_glitched": true}',
        timing_tokens=(12.5, 400, 50),
    )
    assert res.sample_id == "s_001"
    assert res.is_glitched is True
    assert res.confidence == pytest.approx(0.91)
    assert res.predicted_type == GlitchCategory.UI
    assert res.explanation == "Overlap"
    assert res.latency_ms == pytest.approx(12.5)
    assert res.prompt_tokens == 400
    assert res.completion_tokens == 50


def test_build_vlm_prediction_result_handles_null_fields():
    """Verify null JSON glitch_type/confidence map safely to CLEAN/OTHER and default confidence."""
    clean_res = build_vlm_prediction_result(
        sample_id="s_clean",
        parsed={"is_glitched": False, "confidence": None, "glitch_type": None, "explanation": None},
        raw_text='{"is_glitched": false, "glitch_type": null}',
        timing_tokens=(10.0, 300, 80),
    )
    assert clean_res.is_glitched is False
    assert clean_res.predicted_type == GlitchCategory.CLEAN
    assert clean_res.confidence == pytest.approx(0.5)
    assert clean_res.explanation == ""
    assert clean_res.metadata["parse_failed"] is False

    malformed = build_vlm_prediction_result(
        sample_id="s_bad",
        parsed={},
        raw_text="not json",
        timing_tokens=(5.0, 100, 10),
    )
    assert malformed.metadata["parse_failed"] is True
    assert "Malformed or empty" in malformed.explanation

    glitch_res = build_vlm_prediction_result(
        sample_id="s_glitch",
        parsed={"is_glitched": True, "confidence": 0.8, "glitch_type": None},
        raw_text='{"is_glitched": true, "glitch_type": null}',
        timing_tokens=(10.0, 300, 80),
    )
    assert glitch_res.predicted_type == GlitchCategory.OTHER

    word_conf_res = build_vlm_prediction_result(
        sample_id="s_word",
        parsed={"is_glitched": "false", "confidence": "high", "glitch_type": "clean"},
        raw_text='{"is_glitched": "false", "confidence": "high"}',
        timing_tokens=(10.0, 300, 80),
    )
    assert word_conf_res.is_glitched is False
    assert word_conf_res.confidence == pytest.approx(0.90)

    pct_conf_res = build_vlm_prediction_result(
        sample_id="s_pct",
        parsed={"is_glitched": True, "confidence": "85%", "glitch_type": "ui"},
        raw_text='{"is_glitched": true, "confidence": "85%"}',
        timing_tokens=(10.0, 300, 80),
    )
    assert pct_conf_res.confidence == pytest.approx(0.85)


def test_cost_tracker_exact_usd_math_and_summary():
    """Verify exact per-million-token USD math, summary totals, and zero-image guard."""
    tracker = CostTracker(model_name="claude-3-5-sonnet")
    empty_summary = tracker.get_summary()
    assert empty_summary["total_images"] == 0
    assert empty_summary["total_cost_usd"] == 0.0
    assert empty_summary["cost_per_image_usd"] == 0.0

    # $3.00 / 1M input + $15.00 / 1M output -> (1000/1e6)*3 + (200/1e6)*15 = 0.003 + 0.003 = 0.006
    cost1 = tracker.record_inference(prompt_tokens=1000, completion_tokens=200, image_count=1)
    assert cost1 == pytest.approx(0.006)

    cost2 = tracker.record_inference(prompt_tokens=2000, completion_tokens=400, image_count=1)
    assert cost2 == pytest.approx(0.012)

    summary = tracker.get_summary()
    assert summary["total_images"] == 2
    assert summary["total_prompt_tokens"] == 3000
    assert summary["total_completion_tokens"] == 600
    assert summary["total_cost_usd"] == pytest.approx(0.018)
    assert summary["cost_per_image_usd"] == pytest.approx(0.009)


def test_vlm_missing_sdk_vs_placeholder_key_errors(tmp_path, monkeypatch):
    """Verify BaseVLMDetector distinguishes missing SDK from placeholder API keys."""
    from spot_the_glitch.models import vlm_gemini

    samples = generate_sample_fixtures(tmp_path)
    sample = samples[0]

    placeholder_det = GeminiVLMDetector(api_key="your_gemini_api_key_here")
    with pytest.raises(RuntimeError, match="Gemini API key not configured"):
        placeholder_det.predict(sample)

    monkeypatch.setattr(vlm_gemini, "genai", None)
    missing_sdk_det = GeminiVLMDetector(api_key="AIza-test-key")
    with pytest.raises(RuntimeError, match="SDK not installed"):
        missing_sdk_det.predict(sample)


def test_gemini_retries_transient_rate_limit(tmp_path, monkeypatch):
    """Verify GeminiVLMDetector retries 429 rate-limit errors before failing."""
    from spot_the_glitch.models import vlm_gemini

    monkeypatch.setattr(vlm_gemini, "genai", None)
    samples = generate_sample_fixtures(tmp_path)
    sample = samples[0]

    class FakeUsage:
        prompt_token_count = 300
        candidates_token_count = 50

    class FakeResponse:
        text = '{"is_glitched": true, "confidence": 0.9, "glitch_type": "clipping", "explanation": "ok"}'
        usage_metadata = FakeUsage()

    class FlakyClient:
        def __init__(self):
            self.calls = 0
            self.last_contents = []
            self.last_kwargs = {}

        def generate_content(self, contents, **kwargs):
            self.calls += 1
            self.last_contents = contents
            self.last_kwargs = kwargs
            if self.calls == 1:
                raise RuntimeError("429 ResourceExhausted: rate limit exceeded")
            return FakeResponse()

    det = GeminiVLMDetector(api_key="AIza-test-key")
    fake_client = FlakyClient()
    det._client = fake_client
    monkeypatch.setattr("spot_the_glitch.models.vlm_gemini.time.sleep", lambda _s: None)

    res = det.predict(sample)
    assert fake_client.calls == 2
    jpeg_blobs = [item for item in fake_client.last_contents if isinstance(item, dict)]
    assert len(jpeg_blobs) >= 1
    assert all(b["mime_type"] == "image/jpeg" for b in jpeg_blobs)
    assert fake_client.last_kwargs["request_options"]["timeout"] == 120
    assert fake_client.last_kwargs["generation_config"]["response_mime_type"] == "application/json"
    assert res.is_glitched is True
    assert res.predicted_type == GlitchCategory.CLIPPING


def test_gemini_counts_thinking_tokens_in_completion_tokens(tmp_path, monkeypatch):
    """Verify GeminiVLMDetector includes billed thoughts_token_count in completion_tokens."""
    from spot_the_glitch.models import vlm_gemini

    monkeypatch.setattr(vlm_gemini, "genai", None)
    samples = generate_sample_fixtures(tmp_path)
    sample = samples[0]

    class ThinkingUsage:
        prompt_token_count = 500
        candidates_token_count = 100
        thoughts_token_count = 400

    class ThinkingResponse:
        text = '{"is_glitched": false, "confidence": 0.95, "glitch_type": "clean", "explanation": "ok"}'
        usage_metadata = ThinkingUsage()

    class StubClient:
        def generate_content(self, contents, **kwargs):
            return ThinkingResponse()

    det = GeminiVLMDetector(api_key="AIza-test-key")
    det._client = StubClient()
    res = det.predict(sample)
    assert res.prompt_tokens == 500
    assert res.completion_tokens == 500


def test_gemini_handles_empty_candidate_response_without_crashing(tmp_path, monkeypatch):
    """Verify GeminiVLMDetector survives response.text ValueError (empty candidate parts)."""
    from spot_the_glitch.models import vlm_gemini

    monkeypatch.setattr(vlm_gemini, "genai", None)
    monkeypatch.setattr("spot_the_glitch.models.vlm_gemini.time.sleep", lambda _s: None)
    samples = generate_sample_fixtures(tmp_path)
    sample = samples[0]

    class EmptyResponse:
        candidates = []
        usage_metadata = None

        @property
        def text(self):
            raise ValueError("Invalid operation: The `response.text` quick accessor requires a Part")

    class EmptyClient:
        def __init__(self):
            self.calls = 0

        def generate_content(self, contents, **kwargs):
            self.calls += 1
            return EmptyResponse()

    det = GeminiVLMDetector(api_key="AIza-test-key")
    client = EmptyClient()
    det._client = client
    res = det.predict(sample)
    assert client.calls == 2
    assert res.is_glitched is False
    assert res.predicted_type == GlitchCategory.CLEAN


def test_openai_vlm_predict_with_stub_client_and_reference(tmp_path, monkeypatch):
    """Verify OpenAIVLMDetector.predict() works with injected stub client on minimal CI."""
    from types import SimpleNamespace

    from spot_the_glitch.models import vlm_openai

    monkeypatch.setattr(vlm_openai, "OpenAI", None)
    samples = generate_sample_fixtures(tmp_path)
    sample = next(s for s in samples if s.is_glitched and s.reference_image_path is not None)

    captured = {}

    class StubCompletions:
        def create(self, **kwargs):
            captured.update(kwargs)
            return SimpleNamespace(
                choices=[
                    SimpleNamespace(
                        message=SimpleNamespace(
                            content=(
                                '{"is_glitched": true, "confidence": 0.91, '
                                '"glitch_type": "clipping", "explanation": "Mesh penetration."}'
                            )
                        )
                    )
                ],
                usage=SimpleNamespace(prompt_tokens=900, completion_tokens=45),
            )

    stub_client = SimpleNamespace(chat=SimpleNamespace(completions=StubCompletions()))
    det = OpenAIVLMDetector(
        model_name="gpt-4o-mini", api_key="sk-test-key-123", paradigm="reference-based"
    )
    det._client = stub_client
    res = det.predict(sample)

    assert res.is_glitched is True
    assert res.predicted_type == GlitchCategory.CLIPPING
    assert res.confidence == 0.91
    assert res.prompt_tokens == 900
    assert res.completion_tokens == 45
    assert len(captured["messages"][0]["content"]) == 3  # prompt + ref image + test image
    assert "max_completion_tokens" in captured
    assert "max_tokens" not in captured


def test_openai_vlm_retries_transient_rate_limit(tmp_path, monkeypatch):
    """Verify OpenAIVLMDetector retries transient 429 errors before succeeding."""
    from types import SimpleNamespace

    from spot_the_glitch.models import vlm_openai

    monkeypatch.setattr(vlm_openai, "OpenAI", None)
    monkeypatch.setattr("spot_the_glitch.models.vlm_openai.time.sleep", lambda _s: None)
    samples = generate_sample_fixtures(tmp_path)
    sample = samples[0]

    class FlakyCompletions:
        def __init__(self):
            self.calls = 0

        def create(self, **kwargs):
            self.calls += 1
            if self.calls == 1:
                raise RuntimeError("Error code: 429 - Rate limit reached")
            return SimpleNamespace(
                choices=[
                    SimpleNamespace(
                        message=SimpleNamespace(
                            content=(
                                '{"is_glitched": false, "confidence": 0.92, '
                                '"glitch_type": "clean", "explanation": "No defect."}'
                            )
                        )
                    )
                ],
                usage=SimpleNamespace(prompt_tokens=250, completion_tokens=60),
            )

    flaky = FlakyCompletions()
    det = OpenAIVLMDetector(model_name="gpt-6-luna", api_key="sk-test-key-123")
    det._client = SimpleNamespace(chat=SimpleNamespace(completions=flaky))
    res = det.predict(sample)

    assert flaky.calls == 2
    assert res.is_glitched is False
    assert res.predicted_type == GlitchCategory.CLEAN


def test_claude_vlm_predict_with_stub_client_and_reference(tmp_path, monkeypatch):
    """Verify ClaudeVLMDetector.predict() works with injected stub client on minimal CI."""
    from types import SimpleNamespace

    from spot_the_glitch.models import vlm_claude

    monkeypatch.setattr(vlm_claude, "Anthropic", None)
    samples = generate_sample_fixtures(tmp_path)
    sample = next(s for s in samples if s.is_glitched and s.reference_image_path is not None)

    captured = {}

    class StubMessages:
        def create(self, **kwargs):
            captured.update(kwargs)
            return SimpleNamespace(
                content=[
                    SimpleNamespace(
                        text=(
                            '{"is_glitched": true, "confidence": 0.88, '
                            '"glitch_type": "texture", "explanation": "Checkerboard texture."}'
                        )
                    )
                ],
                usage=SimpleNamespace(input_tokens=850, output_tokens=55),
            )

    stub_client = SimpleNamespace(messages=StubMessages())
    det = ClaudeVLMDetector(
        model_name="claude-3-5-sonnet-latest",
        api_key="sk-ant-test-key",
        paradigm="reference-based",
    )
    det._client = stub_client
    res = det.predict(sample)

    assert res.is_glitched is True
    assert res.predicted_type == GlitchCategory.TEXTURE
    assert res.confidence == 0.88
    assert res.prompt_tokens == 850
    assert res.completion_tokens == 55
    assert len(captured["messages"][0]["content"]) == 3  # ref image + test image + prompt
