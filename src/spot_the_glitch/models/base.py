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

    def _prepare_base64_inputs(
        self, sample: GlitchSample, max_dim: int = 1024
    ) -> Tuple[str, Optional[str], str]:
        """Load/resize test & optional reference images and return base64 strings + prompt."""
        from spot_the_glitch.utils.image_utils import image_to_base64

        test_img, ref_img, prompt_text = self._prepare_vlm_inputs(sample, max_dim=max_dim)
        return (
            image_to_base64(test_img),
            image_to_base64(ref_img) if ref_img is not None else None,
            prompt_text,
        )


_CONFIDENCE_WORDS: Dict[str, float] = {
    "very high": 0.95,
    "high": 0.90,
    "medium-high": 0.75,
    "medium": 0.60,
    "moderate": 0.60,
    "medium-low": 0.40,
    "low": 0.30,
    "very low": 0.15,
}


def _parse_confidence(raw_conf: Any, default: float = 0.5) -> float:
    """Parse numeric, percentage, or qualitative confidence values into [0.0, 1.0]."""
    if raw_conf is None or isinstance(raw_conf, bool):
        return default
    if isinstance(raw_conf, (int, float)):
        val = float(raw_conf)
    elif isinstance(raw_conf, str):
        norm = raw_conf.strip().lower()
        if norm in _CONFIDENCE_WORDS:
            return _CONFIDENCE_WORDS[norm]
        stripped = norm.rstrip("%").strip()
        try:
            val = float(stripped)
            if norm.endswith("%"):
                val /= 100.0
        except ValueError:
            return default
    else:
        return default
    if 1.0 < val <= 100.0:
        val /= 100.0
    return max(0.0, min(1.0, val))


def build_vlm_prediction_result(
    sample_id: str,
    parsed: Dict[str, Any],
    raw_text: str,
    timing_tokens: Tuple[float, int, int],
) -> PredictionResult:
    """Map parsed VLM JSON and usage tuple (latency_ms, prompt_toks, comp_toks) to PredictionResult."""
    parse_failed = "is_glitched" not in parsed or parsed.get("is_glitched") is None
    raw_glitched = parsed.get("is_glitched", False)
    if isinstance(raw_glitched, str):
        is_glitched = raw_glitched.strip().lower() in {"true", "1", "yes"}
    else:
        is_glitched = bool(raw_glitched)
    default_type = "clean" if not is_glitched else "other"
    raw_type = parsed.get("glitch_type")
    if not is_glitched and not raw_type:
        predicted_type = GlitchCategory.CLEAN
    else:
        predicted_type = GlitchCategory.from_str(str(raw_type or default_type))
    confidence = _parse_confidence(parsed.get("confidence", 0.5))
    explanation = str(parsed.get("explanation") or parsed.get("reasoning") or "")
    if parse_failed and not explanation:
        explanation = "Malformed or empty VLM response (missing is_glitched)."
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
        metadata={"raw_response": raw_text, "parse_failed": parse_failed},
    )
