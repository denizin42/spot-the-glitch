"""Anthropic Claude Vision-Language Model detector (Claude 3.5 Sonnet, Claude 3.7 Sonnet, Haiku)."""

import os
import time
from typing import Any, Optional

try:
    from anthropic import Anthropic
except ImportError:
    Anthropic = None

from spot_the_glitch.analysis.taxonomy import GlitchCategory
from spot_the_glitch.datasets.base import GlitchSample
from spot_the_glitch.models.base import BaseGlitchDetector, PredictionResult
from spot_the_glitch.models.prompts import build_prompt, parse_vlm_json_response
from spot_the_glitch.utils.image_utils import image_to_base64, resize_with_aspect


class ClaudeVLMDetector(BaseGlitchDetector):
    """VLM Detector utilizing the Anthropic Claude Messages Vision API."""

    def __init__(
        self,
        model_name: str = "claude-3-5-sonnet-latest",
        api_key: Optional[str] = None,
        paradigm: str = "zero-shot",
    ):
        super().__init__(model_name=model_name)
        self.api_key = api_key if api_key is not None else os.getenv("ANTHROPIC_API_KEY")
        self.paradigm = paradigm
        self._client: Optional[Any] = None
        self._init_client()

    def _init_client(self) -> None:
        if not self.api_key or Anthropic is None:
            return
        try:
            self._client = Anthropic(api_key=self.api_key)
        except (ValueError, RuntimeError):
            self._client = None

    def predict(self, sample: GlitchSample) -> PredictionResult:
        if not self.api_key or not self._client:
            raise RuntimeError(
                "Anthropic API key not configured. Set ANTHROPIC_API_KEY in .env or pass api_key."
            )

        t0 = time.time()
        test_b64 = image_to_base64(resize_with_aspect(sample.load_image(), max_dim=1024))
        has_ref = sample.reference_image_path is not None
        ref_img = sample.load_reference_image() if has_ref else None
        prompt_text = build_prompt(paradigm=self.paradigm, has_reference=has_ref)

        content_blocks = []
        if ref_img is not None:
            ref_b64 = image_to_base64(resize_with_aspect(ref_img, max_dim=1024))
            content_blocks.append(
                {
                    "type": "image",
                    "source": {
                        "type": "base64",
                        "media_type": "image/jpeg",
                        "data": ref_b64,
                    },
                }
            )

        content_blocks.extend(
            [
                {
                    "type": "image",
                    "source": {
                        "type": "base64",
                        "media_type": "image/jpeg",
                        "data": test_b64,
                    },
                },
                {"type": "text", "text": prompt_text},
            ]
        )

        response = self._client.messages.create(
            model=self.model_name,
            max_tokens=500,
            messages=[{"role": "user", "content": content_blocks}],
        )
        latency_ms = (time.time() - t0) * 1000.0

        raw_text = "{}"
        if getattr(response, "content", None):
            first_block = response.content[0]
            raw_text = getattr(first_block, "text", "{}") or "{}"

        parsed = parse_vlm_json_response(raw_text)

        is_glitched = bool(parsed.get("is_glitched", False))
        conf = float(parsed.get("confidence", 0.5))
        pred_type = GlitchCategory.from_str(
            parsed.get("glitch_type", "clean" if not is_glitched else "other")
        )
        explanation = str(parsed.get("explanation", parsed.get("reasoning", "")))

        usage = getattr(response, "usage", None)
        prompt_toks = getattr(usage, "input_tokens", 500) if usage else 500
        comp_toks = getattr(usage, "output_tokens", 80) if usage else 80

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
