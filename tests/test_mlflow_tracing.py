"""Tests for optional MLflow GenAI tracing instrumentation across FSM, CLIP, and Gemini."""

import time
from types import SimpleNamespace
from typing import Any, Dict, List

import pytest

from spot_the_glitch.datasets.registry import get_dataset
from spot_the_glitch.evaluation import mlflow_tracing
from spot_the_glitch.evaluation.fsm import VisualQAOracleFSM
from spot_the_glitch.models import vlm_gemini
from spot_the_glitch.models.clip_baseline import CLIPLinearProbeDetector
from spot_the_glitch.models.vlm_gemini import GeminiVLMDetector


class _FakeSpan:
    def __init__(self, name: str, span_type: str, recorder: List[Dict[str, Any]]):
        self.record: Dict[str, Any] = {
            "name": name,
            "span_type": span_type,
            "inputs": None,
            "outputs": None,
            "attributes": {},
        }
        self._recorder = recorder

    def __enter__(self) -> "_FakeSpan":
        self._recorder.append(self.record)
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        return None

    def set_inputs(self, inputs: Any) -> None:
        self.record["inputs"] = inputs

    def set_outputs(self, outputs: Any) -> None:
        self.record["outputs"] = outputs

    def set_attribute(self, key: str, value: Any) -> None:
        self.record["attributes"][key] = value

    def set_attributes(self, attrs: Dict[str, Any]) -> None:
        self.record["attributes"].update(attrs)


class _FakeTracingMLflow:
    def __init__(self) -> None:
        self.tracking_uri: str = ""
        self.experiment_args: Dict[str, Any] = {}
        self.spans: List[Dict[str, Any]] = []
        self.trace_updates: List[Dict[str, Any]] = []
        self._last_trace_id: str = "tr-stub-001"

    def set_tracking_uri(self, uri: str) -> None:
        self.tracking_uri = uri

    def set_experiment(self, **kwargs: Any) -> None:
        self.experiment_args = kwargs

    def start_span(self, name: str = "span", span_type: str = "UNKNOWN") -> _FakeSpan:
        return _FakeSpan(name, span_type, self.spans)

    def update_current_trace(self, **kwargs: Any) -> None:
        self.trace_updates.append(kwargs)

    def get_last_active_trace_id(self) -> str:
        return self._last_trace_id

    def flush_trace_async_logging(self) -> None:
        return None


class _FakeGeminiClient:
    def generate_content(self, contents, generation_config=None, request_options=None):
        del contents, generation_config, request_options
        return SimpleNamespace(
            text=(
                '{"is_glitched": true, "confidence": 0.94, "glitch_type": "clipping", '
                '"explanation": "Sphere intersects torso mesh."}'
            ),
            usage_metadata=SimpleNamespace(
                prompt_token_count=1120,
                candidates_token_count=48,
                thoughts_token_count=12,
            ),
        )


def test_enable_mlflow_tracing_missing_sdk_raises_clear_error(monkeypatch):
    mlflow_tracing.disable_mlflow_tracing()
    monkeypatch.setattr(mlflow_tracing, "_mlflow", None)
    with pytest.raises(RuntimeError, match="pip install mlflow"):
        mlflow_tracing.enable_mlflow_tracing()


def test_traced_span_is_noop_when_disabled_without_sdk(monkeypatch):
    mlflow_tracing.disable_mlflow_tracing()
    monkeypatch.setattr(mlflow_tracing, "_mlflow", None)
    with mlflow_tracing.start_trace_span("test_op", span_type="TOOL") as span:
        assert span is None
        mlflow_tracing.set_span_io(span, inputs={"a": 1}, outputs={"b": 2})
        mlflow_tracing.update_trace_preview(request_preview="req", response_preview="res")


def test_fsm_clip_and_gemini_emit_nested_genai_spans_with_stub(monkeypatch, tmp_path):
    monkeypatch.setattr(mlflow_tracing, "_mlflow", None)
    monkeypatch.setattr(vlm_gemini, "genai", None)
    stub = _FakeTracingMLflow()

    try:
        mlflow_tracing.enable_mlflow_tracing(
            tracking_uri=f"sqlite:///{tmp_path / 'mlflow.db'}",
            experiment_id="1",
            client_module=stub,
        )
        assert stub.experiment_args == {"experiment_id": "1"}

        ds = get_dataset("sample")
        sample = next(s for s in ds.samples if s.is_glitched)

        clip_det = CLIPLinearProbeDetector(c_param=1.0, random_seed=42)
        clip_det.fit(ds.samples, train_split=1.0)

        gemini_det = GeminiVLMDetector(model_name="gemini-3.8-flash", api_key="test-key")
        gemini_det._client = _FakeGeminiClient()

        fsm = VisualQAOracleFSM(min_alert_confidence=0.75)
        terminal, _ = fsm.process_sample(
            sample,
            detector=clip_det,
            clip_clean_threshold=1.01,  # Force escalation to Stage 2 VLM for span check
            vlm_detector=gemini_det,
        )
        assert terminal.value == "FLAGGED_GLITCH"

        span_names = [s["name"] for s in stub.spans]
        assert "visual_qa_oracle_fsm" in span_names
        assert "clip_linear_probe" in span_names
        assert "gemini_vlm_predict" in span_names

        llm_span = next(s for s in stub.spans if s["name"] == "gemini_vlm_predict")
        assert llm_span["span_type"] == "LLM"
        assert llm_span["attributes"]["mlflow.llm.model"] == "gemini-3.8-flash"
        assert llm_span["attributes"]["mlflow.llm.provider"] == "gemini"
        assert llm_span["attributes"]["mlflow.chat.tokenUsage"] == {
            "input_tokens": 1120,
            "output_tokens": 60,
            "total_tokens": 1180,
        }
        assert len(stub.trace_updates) >= 1
        assert "request_preview" in stub.trace_updates[-1]
        assert "response_preview" in stub.trace_updates[-1]
    finally:
        mlflow_tracing.disable_mlflow_tracing()


def test_real_mlflow_sqlite_persisted_trace_readback(monkeypatch, tmp_path):
    mlflow_mod = pytest.importorskip("mlflow")
    monkeypatch.setattr(vlm_gemini, "genai", None)
    db_path = tmp_path / "mlflow.db"

    try:
        mlflow_tracing.enable_mlflow_tracing(
            tracking_uri=f"sqlite:///{db_path}",
            experiment_name="spot-the-glitch-trace-test",
        )
        ds = get_dataset("sample")
        sample = next(s for s in ds.samples if s.is_glitched)

        clip_det = CLIPLinearProbeDetector(c_param=1.0, random_seed=42)
        clip_det.fit(ds.samples, train_split=1.0)

        gemini_det = GeminiVLMDetector(model_name="gemini-3.8-flash", api_key="test-key")
        gemini_det._client = _FakeGeminiClient()

        run_start_ms = int(time.time() * 1000) - 1000
        fsm = VisualQAOracleFSM(min_alert_confidence=0.75)
        fsm.process_sample(
            sample,
            detector=clip_det,
            clip_clean_threshold=1.01,
            vlm_detector=gemini_det,
        )
        trace_id = mlflow_tracing.get_last_trace_id()
        run_end_ms = int(time.time() * 1000) + 1000

        mlflow_tracing.flush_traces()
        assert trace_id is not None
        trace = mlflow_mod.get_trace(trace_id)
        assert trace is not None
        assert run_start_ms <= trace.info.request_time <= run_end_ms
        names = [s.name for s in trace.data.spans]
        assert "visual_qa_oracle_fsm" in names
        assert "clip_linear_probe" in names
        assert "gemini_vlm_predict" in names
    finally:
        mlflow_tracing.disable_mlflow_tracing()
