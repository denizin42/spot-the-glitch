"""OpenAI Vision-Language Model detector (GPT-4o, GPT-4o-mini)."""

import os
import time
from typing import Any, Optional

try:
    from openai import OpenAI
except ImportError:
    OpenAI = None

from spot_the_glitch.analysis.taxonomy import GlitchCategory
from spot_the_glitch.datasets.base import GlitchSample
from spot_the_glitch.models.base import BaseGlitchDetector, PredictionResult
from spot_the_glitch.models.prompts import build_prompt, parse_vlm_json_response
from spot_the_glitch.utils.image_utils import image_to_base64, resize_with_aspect


class OpenAIVLMDetector(BaseGlitchDetector):
    """VLM Detector utilizing OpenAI Vision API."""

    def __init__(
        self,
        model_name: str = "gpt-4o-mini",
        api_key: Optional[str] = None,
        paradigm: str = "zero-shot",
    ):
        super().__init__(model_name=model_name)
        self.api_key = api_key if api_key is not None else os.getenv("OPENAI_API_KEY")
        self.paradigm = paradigm
        self._client: Optional[Any] = None
        self._init_client()

    def _init_client(self) -> None:
        if not self.api_key or OpenAI is None:
            return
        try:
            self._client = OpenAI(api_key=self.api_key)
        except (ValueError, RuntimeError):
            self._client = None

    def predict(self, sample: GlitchSample) -> PredictionResult:
        if not self.api_key or not self._client:
            raise RuntimeError(
                "OpenAI API key not configured. Set OPENAI_API_KEY in .env or pass api_key."
            )

        t0 = time.time()
        test_b64 = image_to_base64(resize_with_aspect(sample.load_image(), max_dim=1024))
        has_ref = sample.reference_image_path is not None
        ref_img = sample.load_reference_image() if has_ref else None
        prompt_text = build_prompt(paradigm=self.paradigm, has_reference=has_ref)

        messages = [
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": prompt_text},
                    {
                        "type": "image_url",
                        "image_url": {"url": f"data:image/jpeg;base64,{test_b64}"},
                    },
                ],
            }
        ]

        if ref_img is not None:
            ref_b64 = image_to_base64(resize_with_aspect(ref_img, max_dim=1024))
            messages[0]["content"].insert(
                1,
                {
                    "type": "image_url",
                    "image_url": {"url": f"data:image/jpeg;base64,{ref_b64}"},
                },
            )

        response = self._client.chat.completions.create(
            model=self.model_name,
            messages=messages,
            response_format={"type": "json_object"},
            max_tokens=500,
        )
        latency_ms = (time.time() - t0) * 1000.0

        raw_text = response.choices[0].message.content or "{}"
        parsed = parse_vlm_json_response(raw_text)

        is_glitched = bool(parsed.get("is_glitched", False))
        conf = float(parsed.get("confidence", 0.5))
        pred_type = GlitchCategory.from_str(
            parsed.get("glitch_type", "clean" if not is_glitched else "other")
        )
        explanation = str(parsed.get("explanation", parsed.get("reasoning", "")))

        prompt_toks = response.usage.prompt_tokens if response.usage else 500
        comp_toks = response.usage.completion_tokens if response.usage else 80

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
