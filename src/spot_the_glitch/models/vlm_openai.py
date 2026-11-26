"""OpenAI Vision-Language Model detector (GPT-4o, GPT-4o-mini)."""

import time
from typing import Any, Optional

try:
    from openai import OpenAI
except ImportError:
    OpenAI = None

from spot_the_glitch.datasets.base import GlitchSample
from spot_the_glitch.models.base import (
    BaseVLMDetector,
    PredictionResult,
    build_vlm_prediction_result,
)
from spot_the_glitch.models.prompts import parse_vlm_json_response
from spot_the_glitch.utils.image_utils import image_to_base64


class OpenAIVLMDetector(BaseVLMDetector):
    """VLM Detector utilizing OpenAI Vision API."""

    def __init__(
        self,
        model_name: str = "gpt-4o-mini",
        api_key: Optional[str] = None,
        paradigm: str = "zero-shot",
    ):
        super().__init__(
            model_name=model_name,
            api_key=api_key,
            env_var="OPENAI_API_KEY",
            sdk_available=OpenAI is not None,
            provider_label="OpenAI",
            paradigm=paradigm,
        )

    def _create_client(self) -> Any:
        return OpenAI(api_key=self.api_key)

    def predict(self, sample: GlitchSample) -> PredictionResult:
        client = self._require_client()
        t0 = time.time()
        test_img, ref_img, prompt_text = self._prepare_vlm_inputs(sample)
        test_b64 = image_to_base64(test_img)

        content: list[dict[str, Any]] = [{"type": "text", "text": prompt_text}]
        if ref_img is not None:
            ref_b64 = image_to_base64(ref_img)
            content.append(
                {
                    "type": "image_url",
                    "image_url": {"url": f"data:image/jpeg;base64,{ref_b64}"},
                }
            )
        content.append(
            {
                "type": "image_url",
                "image_url": {"url": f"data:image/jpeg;base64,{test_b64}"},
            }
        )

        response = client.chat.completions.create(
            model=self.model_name,
            messages=[{"role": "user", "content": content}],
            response_format={"type": "json_object"},
            max_tokens=500,
        )
        latency_ms = (time.time() - t0) * 1000.0

        raw_text = response.choices[0].message.content or "{}"
        parsed = parse_vlm_json_response(raw_text)
        prompt_toks = response.usage.prompt_tokens if response.usage else 500
        comp_toks = response.usage.completion_tokens if response.usage else 80
        return build_vlm_prediction_result(
            sample.sample_id, parsed, raw_text, (latency_ms, prompt_toks, comp_toks)
        )
