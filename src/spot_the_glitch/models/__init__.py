"""Models package providing CLIP baselines and VLM detectors."""

from typing import Optional

from spot_the_glitch.models.base import BaseGlitchDetector, PredictionResult
from spot_the_glitch.models.clip_baseline import CLIPLinearProbeDetector
from spot_the_glitch.models.vlm_claude import ClaudeVLMDetector
from spot_the_glitch.models.vlm_gemini import GeminiVLMDetector
from spot_the_glitch.models.vlm_mock import MockVLMDetector
from spot_the_glitch.models.vlm_openai import OpenAIVLMDetector


def get_detector(
    name: str,
    paradigm: str = "zero-shot",
    api_key: Optional[str] = None,
    mock: bool = False,
) -> BaseGlitchDetector:
    """Factory function to instantiate detector / model by identifier."""
    norm = name.lower()

    if mock or "mock" in norm:
        return MockVLMDetector(model_name=name)

    if "clip" in norm:
        return CLIPLinearProbeDetector(model_name=name)

    if "gemini" in norm:
        return GeminiVLMDetector(model_name=name, api_key=api_key, paradigm=paradigm)

    if "gpt" in norm or "openai" in norm:
        return OpenAIVLMDetector(model_name=name, api_key=api_key, paradigm=paradigm)

    if "claude" in norm or "anthropic" in norm:
        return ClaudeVLMDetector(model_name=name, api_key=api_key, paradigm=paradigm)

    raise ValueError(
        f"Unknown detector model '{name}'. Available: clip, gemini-2.5-flash, gpt-4o, claude-3-5-sonnet, mock-vlm"
    )


__all__ = [
    "BaseGlitchDetector",
    "PredictionResult",
    "CLIPLinearProbeDetector",
    "ClaudeVLMDetector",
    "GeminiVLMDetector",
    "OpenAIVLMDetector",
    "MockVLMDetector",
    "get_detector",
]
