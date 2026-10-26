"""Google Gemini Vision-Language Model detector."""

import os
import time
from typing import Any, Optional

try:
    import google.generativeai as genai
except ImportError:
    genai = None

from spot_the_glitch.analysis.taxonomy import GlitchCategory
from spot_the_glitch.datasets.base import GlitchSample
from spot_the_glitch.models.base import BaseGlitchDetector, PredictionResult
from spot_the_glitch.models.prompts import build_prompt, parse_vlm_json_response
from spot_the_glitch.utils.image_utils import resize_with_aspect


class GeminiVLMDetector(BaseGlitchDetector):
    """VLM Detector utilizing Google Gemini multimodal API."""

    def __init__(
        self,
        model_name: str = "gemini-2.5-flash",
        api_key: Optional[str] = None,
        paradigm: str = "zero-shot",
    ):
        super().__init__(model_name=model_name)
        self.api_key = api_key if api_key is not None else os.getenv("GEMINI_API_KEY")
        self.paradigm = paradigm
        self._client: Optional[Any] = None
        self._init_client()

    def _init_client(self) -> None:
        if not self.api_key or genai is None:
            return
        try:
            genai.configure(api_key=self.api_key)
            self._client = genai.GenerativeModel(self.model_name)
        except (ValueError, RuntimeError):
            self._client = None

    def predict(self, sample: GlitchSample) -> PredictionResult:
        if not self.api_key or not self._client:
            raise RuntimeError(
                "Gemini API key not configured. Set GEMINI_API_KEY in .env or pass api_key."
            )

        t0 = time.time()
        test_img = resize_with_aspect(sample.load_image(), max_dim=1024)
        has_ref = sample.reference_image_path is not None
        ref_img = sample.load_reference_image() if has_ref else None
        prompt_text = build_prompt(paradigm=self.paradigm, has_reference=has_ref)

        contents = []
        if ref_img is not None:
            contents.append("Reference Clean Frame:")
            contents.append(resize_with_aspect(ref_img, max_dim=1024))
            contents.append("Test Frame to Inspect:")

        contents.append(test_img)
        contents.append(prompt_text)

        response = self._client.generate_content(contents)
        latency_ms = (time.time() - t0) * 1000.0

        raw_text = response.text or ""
        parsed = parse_vlm_json_response(raw_text)

        is_glitched = bool(parsed.get("is_glitched", False))
        conf = float(parsed.get("confidence", 0.5))
        pred_type = GlitchCategory.from_str(
            parsed.get("glitch_type", "clean" if not is_glitched else "other")
        )
        explanation = str(parsed.get("explanation", parsed.get("reasoning", raw_text[:200])))

        # Token usage
        prompt_toks = 350
        comp_toks = 80
        if hasattr(response, "usage_metadata") and response.usage_metadata:
            prompt_toks = getattr(response.usage_metadata, "prompt_token_count", prompt_toks)
            comp_toks = getattr(response.usage_metadata, "candidates_token_count", comp_toks)

        return PredictionResult(
            sample_id=sample.sample_id,
            is_glitched=is_glitched,
            confidence=conf,
            predicted_type=pred_type,
            explanation=explanation,
            latency_ms=latency_ms,
            prompt_tokens=prompt_toks,
            completion_tokens=comp_toks,
            metadata={"raw_response": raw_text},
        )
