"""Base detector abstractions and prediction models."""

import os
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

from PIL import Image

from spot_the_glitch.analysis.taxonomy import GlitchCategory
from spot_the_glitch.datasets.base import GlitchSample
from spot_the_glitch.models.prompts import build_prompt
from spot_the_glitch.utils.image_utils import resize_with_aspect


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


class BaseVLMDetector(BaseGlitchDetector):
    """Shared base for API-backed multimodal VLM detectors (Gemini, OpenAI, Claude)."""

    def __init__(
        self,
        model_name: str,
        api_key: Optional[str],
        env_var: str,
        sdk_available: bool,
        provider_label: str,
        paradigm: str = "zero-shot",
    ):
        super().__init__(model_name=model_name)
        self.api_key = api_key if api_key is not None else os.getenv(env_var)
        self.paradigm = paradigm
        self._env_var = env_var
        self._provider_label = provider_label
        self._sdk_available = sdk_available
        self._client: Optional[Any] = None
        if self._has_valid_api_key() and sdk_available:
            try:
                self._client = self._create_client()
            except (ValueError, RuntimeError):
                self._client = None

    def _has_valid_api_key(self) -> bool:
        """Return True if an actual non-placeholder API key is configured."""
        if not self.api_key:
            return False
        cleaned = self.api_key.strip()
        return bool(cleaned) and not (cleaned.startswith("your_") and cleaned.endswith("_here"))

    @abstractmethod
    def _create_client(self) -> Any:
        """Instantiate the underlying provider SDK client."""

    def _require_client(self) -> Any:
        """Return configured SDK client or raise a clear RuntimeError."""
        if not self._has_valid_api_key():
            raise RuntimeError(
                f"{self._provider_label} API key not configured. "
                f"Set {self._env_var} in .env or pass api_key."
            )
        if self._client is not None:
            return self._client
        if not self._sdk_available:
            raise RuntimeError(
                f"{self._provider_label} SDK not installed. "
                f"Run `pip install -r requirements.txt` and restart the kernel."
            )
        raise RuntimeError(
            f"{self._provider_label} client failed to initialize. "
            f"Check {self._env_var} and installed SDK version."
        )

    def _prepare_vlm_inputs(
        self, sample: GlitchSample, max_dim: int = 1024
    ) -> Tuple[Image.Image, Optional[Image.Image], str]:
        """Load/resize test and optional reference images plus paradigm prompt."""
        test_img = resize_with_aspect(sample.load_image(), max_dim=max_dim)
        has_ref = sample.reference_image_path is not None
        ref_img = sample.load_reference_image() if has_ref else None
        if ref_img is not None:
            ref_img = resize_with_aspect(ref_img, max_dim=max_dim)
        prompt_text = build_prompt(paradigm=self.paradigm, has_reference=has_ref)
        return test_img, ref_img, prompt_text


def build_vlm_prediction_result(
    sample_id: str,
    parsed: Dict[str, Any],
    raw_text: str,
    timing_tokens: Tuple[float, int, int],
) -> PredictionResult:
    """Map parsed VLM JSON and usage tuple (latency_ms, prompt_toks, comp_toks) to PredictionResult."""
    is_glitched = bool(parsed.get("is_glitched", False))
    default_type = "clean" if not is_glitched else "other"
    raw_type = parsed.get("glitch_type")
    if not is_glitched and not raw_type:
        predicted_type = GlitchCategory.CLEAN
    else:
        predicted_type = GlitchCategory.from_str(str(raw_type or default_type))
    raw_conf = parsed.get("confidence", 0.5)
    confidence = float(raw_conf) if raw_conf is not None else 0.5
    explanation = str(parsed.get("explanation") or parsed.get("reasoning") or "")
    latency_ms, prompt_tokens, completion_tokens = timing_tokens
    return PredictionResult(
        sample_id=sample_id,
        is_glitched=is_glitched,
        confidence=confidence,
        predicted_type=predicted_type,
        explanation=explanation,
        latency_ms=latency_ms,
        prompt_tokens=prompt_tokens,
        completion_tokens=completion_tokens,
        metadata={"raw_response": raw_text},
    )
