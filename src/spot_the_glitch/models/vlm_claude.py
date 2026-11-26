"""Anthropic Claude Vision-Language Model detector (Claude 3.5 Sonnet, Claude 3.7 Sonnet, Haiku)."""

import time
from typing import Any, Optional

try:
    from anthropic import Anthropic
except ImportError:
    Anthropic = None

from spot_the_glitch.datasets.base import GlitchSample
from spot_the_glitch.models.base import (
    BaseVLMDetector,
    PredictionResult,
    build_vlm_prediction_result,
)
from spot_the_glitch.models.prompts import parse_vlm_json_response
from spot_the_glitch.utils.image_utils import image_to_base64


class ClaudeVLMDetector(BaseVLMDetector):
    """VLM Detector utilizing the Anthropic Claude Messages Vision API."""

    def __init__(
        self,
        model_name: str = "claude-3-5-sonnet-latest",
        api_key: Optional[str] = None,
        paradigm: str = "zero-shot",
    ):
        super().__init__(
            model_name=model_name,
            api_key=api_key,
            env_var="ANTHROPIC_API_KEY",
            sdk_available=Anthropic is not None,
            provider_label="Anthropic",
            paradigm=paradigm,
        )

    def _create_client(self) -> Any:
        return Anthropic(api_key=self.api_key)

    def predict(self, sample: GlitchSample) -> PredictionResult:
        client = self._require_client()
        t0 = time.time()
        test_img, ref_img, prompt_text = self._prepare_vlm_inputs(sample)
        test_b64 = image_to_base64(test_img)

        content_blocks: list[dict[str, Any]] = []
        if ref_img is not None:
            ref_b64 = image_to_base64(ref_img)
            content_blocks.append(
                {
                    "type": "image",
                    "source": {"type": "base64", "media_type": "image/jpeg", "data": ref_b64},
                }
            )

        content_blocks.extend(
            [
                {
                    "type": "image",
                    "source": {"type": "base64", "media_type": "image/jpeg", "data": test_b64},
                },
                {"type": "text", "text": prompt_text},
            ]
        )

        response = client.messages.create(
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
        usage = getattr(response, "usage", None)
        prompt_toks = getattr(usage, "input_tokens", 500) if usage else 500
        comp_toks = getattr(usage, "output_tokens", 80) if usage else 80

        return build_vlm_prediction_result(
            sample.sample_id, parsed, raw_text, (latency_ms, prompt_toks, comp_toks)
        )
