"""Base detector abstractions and prediction models."""

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any, Dict, List, Tuple

from spot_the_glitch.analysis.taxonomy import GlitchCategory
from spot_the_glitch.datasets.base import GlitchSample


@dataclass
class PredictionResult:
    """Result of running a detector or VLM on a GlitchSample."""

    sample_id: str
    is_glitched: bool
    confidence: float
    predicted_type: GlitchCategory
    explanation: str = ""
    latency_ms: float = 0.0
    prompt_tokens: int = 0
    completion_tokens: int = 0
    metadata: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "sample_id": self.sample_id,
            "is_glitched": self.is_glitched,
            "confidence": round(self.confidence, 4),
            "predicted_type": self.predicted_type.value,
            "explanation": self.explanation,
            "latency_ms": round(self.latency_ms, 2),
            "prompt_tokens": self.prompt_tokens,
            "completion_tokens": self.completion_tokens,
            "metadata": self.metadata,
        }


class BaseGlitchDetector(ABC):
    """Abstract interface for both lightweight baselines (CLIP) and VLMs."""

    def __init__(self, model_name: str):
        self.model_name = model_name

    @abstractmethod
    def predict(self, sample: GlitchSample) -> PredictionResult:
        """Run detection on a single sample."""
        pass

    def predict_batch(self, samples: List[GlitchSample]) -> List[PredictionResult]:
        """Run detection on a list of samples."""
        return [self.predict(s) for s in samples]


def build_vlm_prediction_result(
    sample_id: str,
    parsed: Dict[str, Any],
    raw_text: str,
    timing_tokens: Tuple[float, int, int],
) -> PredictionResult:
    """Map parsed VLM JSON and usage tuple (latency_ms, prompt_toks, comp_toks) to PredictionResult."""
    is_glitched = bool(parsed.get("is_glitched", False))
    default_type = "clean" if not is_glitched else "other"
    latency_ms, prompt_tokens, completion_tokens = timing_tokens
    return PredictionResult(
        sample_id=sample_id,
        is_glitched=is_glitched,
        confidence=float(parsed.get("confidence", 0.5)),
        predicted_type=GlitchCategory.from_str(parsed.get("glitch_type", default_type)),
        explanation=str(parsed.get("explanation", parsed.get("reasoning", ""))),
        latency_ms=latency_ms,
        prompt_tokens=prompt_tokens,
        completion_tokens=completion_tokens,
        metadata={"raw_response": raw_text},
    )
