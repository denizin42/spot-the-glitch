"""Anthropic Claude Vision-Language Model detector (Claude Sonnet 5.5, Haiku 5.5)."""

import time
from typing import Any, Optional, Tuple

from PIL import Image

try:
    from anthropic import Anthropic
except ImportError:
    Anthropic = None

from spot_the_glitch.datasets.base import GlitchSample
from spot_the_glitch.evaluation.mlflow_tracing import (
    record_vlm_span_outputs,
    set_span_io,
    start_trace_span,
)
from spot_the_glitch.models.base import (
    BaseVLMDetector,
    PredictionResult,
    build_vlm_prediction_result,
)
from spot_the_glitch.models.prompts import (
    CLAUDE_CONSERVATIVE_SYSTEM_PROMPT,
    CLAUDE_FEW_SHOT_SYSTEM_PROMPT,
    CONSERVATIVE_SYSTEM_PROMPT,
    FEW_SHOT_SYSTEM_PROMPT,
    parse_vlm_json_response,
)

# Error text that means "try again later" rather than "this request is wrong"
_TRANSIENT_MARKERS = (
    "429",
    "500",
    "502",
    "503",
    "504",
    "529",
    "rate limit",
    "rate_limit",
    "timeout",
    "timed out",
    "overloaded",
    "connection",
)

# Claude refuses prompts that ask it to output its chain-of-thought, so few-shot and
# conservative use reworded Claude-only prompts (zero-shot / reference-based unchanged).
_CLAUDE_PROMPT_OVERRIDES = {
    FEW_SHOT_SYSTEM_PROMPT: CLAUDE_FEW_SHOT_SYSTEM_PROMPT,
    CONSERVATIVE_SYSTEM_PROMPT: CLAUDE_CONSERVATIVE_SYSTEM_PROMPT,
}


class ClaudeVLMDetector(BaseVLMDetector):
    """VLM Detector utilizing the Anthropic Claude Messages Vision API with retry and tracing."""

    def __init__(
        self,
        model_name: str = "claude-sonnet-5-5",
        api_key: Optional[str] = None,
        paradigm: str = "zero-shot",
        max_tokens: int = 1536,
        max_retries: int = 5,
        timeout_seconds: float = 120.0,
    ):
        self.max_tokens = max_tokens
        self.max_retries = max_retries
        self.timeout_seconds = timeout_seconds
        super().__init__(
            model_name=model_name,
            api_key=api_key,
            env_var="ANTHROPIC_API_KEY",
            sdk_available=Anthropic is not None,
            provider_label="Anthropic",
            paradigm=paradigm,
        )

    def _prepare_vlm_inputs(
        self, sample: GlitchSample, max_dim: int = 1024
    ) -> Tuple[Image.Image, Optional[Image.Image], str]:
        """Same as the base class, but swaps in Claude-safe wording for few-shot / conservative."""
        test_img, ref_img, prompt_text = super()._prepare_vlm_inputs(sample, max_dim=max_dim)
        return test_img, ref_img, _CLAUDE_PROMPT_OVERRIDES.get(prompt_text, prompt_text)

    def _create_client(self) -> Any:
        return Anthropic(api_key=self.api_key, timeout=self.timeout_seconds)

    def _call_with_retry(self, client: Any, content_blocks: list[dict[str, Any]]) -> Any:
        """Send one Messages API request, retrying rate limits / overloads with backoff."""
        last_exc: Optional[Exception] = None
        for attempt in range(self.max_retries):
            try:
                return client.messages.create(
                    model=self.model_name,
                    max_tokens=self.max_tokens,
                    messages=[{"role": "user", "content": content_blocks}],
                )
            except Exception as exc:
                last_exc = exc
                msg = str(exc).lower()
                is_transient = any(marker in msg for marker in _TRANSIENT_MARKERS)
                if not is_transient or attempt == self.max_retries - 1:
                    raise
                time.sleep(min(2**attempt, 16))
        raise RuntimeError(f"Anthropic request failed after retries: {last_exc}")

    @staticmethod
    def _extract_text(response: Any) -> str:
        """Join every text block in the reply (skips non-text blocks such as thinking)."""
        text_parts = [
            getattr(block, "text", "") or ""
            for block in (getattr(response, "content", None) or [])
            if getattr(block, "type", "text") == "text"
        ]
        joined_text = "".join(text_parts).strip()
        return joined_text or "{}"

    def predict(self, sample: GlitchSample) -> PredictionResult:
        with start_trace_span("claude_vlm_predict", span_type="LLM") as span:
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
                    "mlflow.llm.provider": "anthropic",
                    "spot_the_glitch.paradigm": self.paradigm,
                },
            )
            client = self._require_client()
            t0 = time.time()
            test_b64, ref_b64, prompt_text = self._prepare_base64_inputs(sample)

            content_blocks: list[dict[str, Any]] = []
            if ref_b64 is not None:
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

            response = self._call_with_retry(client, content_blocks)
            latency_ms = (time.time() - t0) * 1000.0

            raw_text = self._extract_text(response)
            parsed = parse_vlm_json_response(raw_text)
            usage = getattr(response, "usage", None)
            prompt_toks = getattr(usage, "input_tokens", 500) if usage else 500
            comp_toks = getattr(usage, "output_tokens", 80) if usage else 80
            result = build_vlm_prediction_result(
                sample.sample_id, parsed, raw_text, (latency_ms, prompt_toks, comp_toks)
            )
            record_vlm_span_outputs(span, result, raw_text, self.model_name, "anthropic")
            return result
