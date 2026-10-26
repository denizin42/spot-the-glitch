"""Base detector abstractions and prediction models."""

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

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
