"""Google Gemini Vision-Language Model detector."""

import io
import time
from typing import Any, Dict, Optional

from PIL import Image

try:
    import google.generativeai as genai
except ImportError:
    genai = None

from spot_the_glitch.datasets.base import GlitchSample
from spot_the_glitch.evaluation.mlflow_tracing import set_span_io, start_trace_span
from spot_the_glitch.models.base import (
    BaseVLMDetector,
    PredictionResult,
    build_vlm_prediction_result,
)
from spot_the_glitch.models.prompts import parse_vlm_json_response


def _image_to_jpeg_blob(img: Image.Image, quality: int = 80) -> Dict[str, Any]:
    """Encode a PIL Image as a compact JPEG inline blob (~20-30x smaller than default PNG)."""
    buf = io.BytesIO()
    img.convert("RGB").save(buf, format="JPEG", quality=quality, optimize=True)
    return {"mime_type": "image/jpeg", "data": buf.getvalue()}


def _extract_response_text(response: Any) -> str:
    """Safely extract text from a Gemini response even when candidate parts are empty."""
    if response is None:
        return ""
    try:
        return response.text or ""
    except (ValueError, AttributeError):
        candidates = getattr(response, "candidates", None) or []
        for cand in candidates:
            content = getattr(cand, "content", None)
            parts = getattr(content, "parts", None) or []
            texts = [getattr(p, "text", "") for p in parts if getattr(p, "text", "")]
            if texts:
                return "\n".join(texts)
        return ""


class GeminiVLMDetector(BaseVLMDetector):
    """VLM Detector utilizing Google Gemini multimodal API."""

    def __init__(
        self,
        model_name: str = "gemini-2.5-flash",
        api_key: Optional[str] = None,
        paradigm: str = "zero-shot",
    ):
        super().__init__(
            model_name=model_name,
            api_key=api_key,
            env_var="GEMINI_API_KEY",
            sdk_available=genai is not None,
            provider_label="Gemini",
            paradigm=paradigm,
        )

    def _create_client(self) -> Any:
        genai.configure(api_key=self.api_key, transport="rest")
        return genai.GenerativeModel(self.model_name)

    def predict(self, sample: GlitchSample) -> PredictionResult:
        client = self._require_client()
        t0 = time.time()
        test_img, ref_img, prompt_text = self._prepare_vlm_inputs(sample, max_dim=640)

        with start_trace_span("gemini_vlm_predict", span_type="LLM") as span:
            set_span_io(
                span,
                inputs={
                    "sample_id": sample.sample_id,
                    "model": self.model_name,
                    "paradigm": self.paradigm,
                    "has_reference": ref_img is not None,
                    "prompt_text": prompt_text,
                },
            )

            contents: list[Any] = []
            if ref_img is not None:
                contents.extend(
                    ["Reference Clean Frame:", _image_to_jpeg_blob(ref_img), "Test Frame to Inspect:"]
                )

            contents.extend([_image_to_jpeg_blob(test_img), prompt_text])

            response = None
            raw_text = ""
            gen_config = {"response_mime_type": "application/json", "temperature": 0.0}
            req_opts = {"timeout": 120}
            empty_retries = 0
            for attempt in range(5):
                try:
                    response = client.generate_content(
                        contents,
                        generation_config=gen_config,
                        request_options=req_opts,
                    )
                    raw_text = _extract_response_text(response)
                    if raw_text or empty_retries >= 1:
                        break
                    empty_retries += 1
                    time.sleep(1.0)
                except Exception as exc:
                    msg = str(exc).lower()
                    is_transient = any(
                        tok in msg
                        for tok in (
                            "429",
                            "503",
                            "504",
                            "resourceexhausted",
                            "rate limit",
                            "quota",
                            "timeout",
                            "deadline",
                            "unavailable",
                            "stream removed",
                            "connection",
                        )
                    )
                    if not is_transient or attempt == 4:
                        raise
                    time.sleep(2.0 * (2**attempt))

            latency_ms = (time.time() - t0) * 1000.0

            parsed = parse_vlm_json_response(raw_text)
            if "explanation" not in parsed and "reasoning" not in parsed:
                parsed["explanation"] = (
                    raw_text[:200] or "Empty Gemini response (no content parts)."
                )

            prompt_toks = 350
            comp_toks = 80
            if hasattr(response, "usage_metadata") and response.usage_metadata:
                usage = response.usage_metadata
                prompt_toks = getattr(usage, "prompt_token_count", prompt_toks) or prompt_toks
                cand_toks = getattr(usage, "candidates_token_count", comp_toks) or 0
                thought_toks = getattr(usage, "thoughts_token_count", 0) or 0
                comp_toks = (cand_toks + thought_toks) or comp_toks

            result = build_vlm_prediction_result(
                sample.sample_id, parsed, raw_text, (latency_ms, prompt_toks, comp_toks)
            )
            set_span_io(
                span,
                outputs={
                    "is_glitched": result.is_glitched,
                    "predicted_type": result.predicted_type.value,
                    "confidence": round(result.confidence, 4),
                    "explanation": result.explanation,
                    "raw_response": raw_text,
                },
                attributes={
                    "mlflow.llm.model": self.model_name,
                    "mlflow.llm.provider": "gemini",
                    "mlflow.chat.tokenUsage": {
                        "input_tokens": int(prompt_toks),
                        "output_tokens": int(comp_toks),
                        "total_tokens": int(prompt_toks + comp_toks),
                    },
                },
            )
            return result
