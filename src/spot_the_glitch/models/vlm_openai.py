"""OpenAI Vision-Language Model detector (GPT-6, GPT-5, GPT-4.1, GPT-4o)."""

import time
from typing import Any, Optional

try:
    from openai import OpenAI
except ImportError:
    OpenAI = None

from spot_the_glitch.datasets.base import GlitchSample
from spot_the_glitch.evaluation.mlflow_tracing import set_span_io, start_trace_span
from spot_the_glitch.models.base import (
    BaseVLMDetector,
    PredictionResult,
    build_vlm_prediction_result,
)
from spot_the_glitch.models.prompts import parse_vlm_json_response

_TRANSIENT_MARKERS = (
    "429",
    "500",
    "502",
    "503",
    "504",
    "rate limit",
    "timeout",
    "timed out",
    "overloaded",
    "connection",
)


class OpenAIVLMDetector(BaseVLMDetector):
    """VLM Detector utilizing OpenAI Vision API with retry and optional MLflow tracing."""

    def __init__(
        self,
        model_name: str = "gpt-4o-mini",
        api_key: Optional[str] = None,
        paradigm: str = "zero-shot",
        max_completion_tokens: int = 1536,
        max_retries: int = 5,
        timeout_seconds: float = 120.0,
    ):
        self.max_completion_tokens = max_completion_tokens
        self.max_retries = max_retries
        self.timeout_seconds = timeout_seconds
        super().__init__(
            model_name=model_name,
            api_key=api_key,
            env_var="OPENAI_API_KEY",
            sdk_available=OpenAI is not None,
            provider_label="OpenAI",
            paradigm=paradigm,
        )

    def _create_client(self) -> Any:
        return OpenAI(api_key=self.api_key, timeout=self.timeout_seconds)

    def _call_with_retry(self, client: Any, content: list[dict[str, Any]]) -> Any:
        last_exc: Optional[Exception] = None
        for attempt in range(self.max_retries):
            try:
                return client.chat.completions.create(
                    model=self.model_name,
                    messages=[{"role": "user", "content": content}],
                    response_format={"type": "json_object"},
                    max_completion_tokens=self.max_completion_tokens,
                )
            except Exception as exc:
                last_exc = exc
                msg = str(exc).lower()
                is_transient = any(marker in msg for marker in _TRANSIENT_MARKERS)
                if not is_transient or attempt == self.max_retries - 1:
                    raise
                time.sleep(min(2**attempt, 16))
        raise RuntimeError(f"OpenAI request failed after retries: {last_exc}")

    def predict(self, sample: GlitchSample) -> PredictionResult:
        with start_trace_span("openai_vlm_predict", span_type="LLM") as span:
            set_span_io(
                span,
                inputs={
                    "sample_id": sample.sample_id,
                    "model": self.model_name,
                    "paradigm": self.paradigm,
                    "has_reference": sample.reference_image_path is not None,
                },
                attributes={
                    "mlflow.llm.model": self.model_name,
                    "mlflow.llm.provider": "openai",
                    "spot_the_glitch.paradigm": self.paradigm,
                },
            )
            client = self._require_client()
            t0 = time.time()
            test_b64, ref_b64, prompt_text = self._prepare_base64_inputs(sample)

            content: list[dict[str, Any]] = [{"type": "text", "text": prompt_text}]
            if ref_b64 is not None:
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

            response = self._call_with_retry(client, content)
            latency_ms = (time.time() - t0) * 1000.0

            raw_text = response.choices[0].message.content or "{}"
            parsed = parse_vlm_json_response(raw_text)
            prompt_toks = response.usage.prompt_tokens if response.usage else 500
            comp_toks = response.usage.completion_tokens if response.usage else 80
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
                    "mlflow.llm.provider": "openai",
                    "mlflow.chat.tokenUsage": {
                        "input_tokens": int(prompt_toks),
                        "output_tokens": int(comp_toks),
                        "total_tokens": int(prompt_toks + comp_toks),
                    },
                },
            )
            return result
