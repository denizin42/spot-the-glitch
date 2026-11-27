"""Optional MLflow GenAI tracing instrumentation for Spot the Glitch.

Provides CI-safe, opt-in span helpers following MLflow 3.x tracing best practices
(CHAIN -> TOOL / LLM spans, `mlflow.chat.tokenUsage`, and clean root previews).
When disabled or when `mlflow` is not installed, all helpers are zero-overhead no-ops.
"""

import os
from contextlib import contextmanager
from typing import Any, Dict, Iterator, Optional

os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")

try:
    import mlflow as _mlflow  # type: ignore[import-not-found]
except ImportError:  # pragma: no cover - verified via monkeypatch in CI
    _mlflow = None

from spot_the_glitch.evaluation.mlflow_tracker import (
    _default_tracking_uri,
    _ensure_sqlite_parent,
)

_TRACING_ENABLED: bool = False
_ACTIVE_CLIENT: Optional[Any] = None


def enable_mlflow_tracing(
    tracking_uri: Optional[str] = None,
    experiment_id: Optional[str] = None,
    experiment_name: Optional[str] = None,
    client_module: Optional[Any] = None,
) -> str:
    """Enable MLflow GenAI tracing and configure the target tracking URI and experiment.

    Consolidates traces under `sqlite:///mlruns/mlflow.db` by default (reusing
    `MLFLOW_TRACKING_URI` if set) so Runs and GenAI Traces live in the same database.
    """
    global _TRACING_ENABLED, _ACTIVE_CLIENT

    mlf = client_module if client_module is not None else _mlflow
    if mlf is None:
        raise RuntimeError(
            "MLflow SDK is not installed. Run: pip install mlflow "
            "(or pip install -e '.[tracking]')."
        )

    uri = tracking_uri or _default_tracking_uri()
    _ensure_sqlite_parent(uri)
    mlf.set_tracking_uri(uri)

    if experiment_id is not None:
        mlf.set_experiment(experiment_id=str(experiment_id))
    else:
        exp_name = (
            experiment_name
            or os.getenv("MLFLOW_EXPERIMENT_NAME", "").strip()
            or "spot-the-glitch"
        )
        mlf.set_experiment(experiment_name=exp_name)

    _ACTIVE_CLIENT = mlf
    _TRACING_ENABLED = True
    return uri


def disable_mlflow_tracing() -> None:
    """Disable in-process MLflow GenAI tracing."""
    global _TRACING_ENABLED, _ACTIVE_CLIENT
    _TRACING_ENABLED = False
    _ACTIVE_CLIENT = None


def is_tracing_enabled() -> bool:
    """Return True when MLflow GenAI tracing is active."""
    return _TRACING_ENABLED and _ACTIVE_CLIENT is not None


@contextmanager
def start_trace_span(name: str, span_type: str = "UNKNOWN") -> Iterator[Optional[Any]]:
    """Open an MLflow trace span when tracing is enabled; yield None otherwise."""
    if not is_tracing_enabled():
        yield None
        return

    assert _ACTIVE_CLIENT is not None
    with _ACTIVE_CLIENT.start_span(name=name, span_type=span_type) as span:
        yield span


def set_span_io(
    span: Optional[Any],
    inputs: Optional[Dict[str, Any]] = None,
    outputs: Optional[Dict[str, Any]] = None,
    attributes: Optional[Dict[str, Any]] = None,
) -> None:
    """Populate inputs, outputs, and attributes on an active span if present."""
    if span is None:
        return
    if inputs is not None:
        span.set_inputs(inputs)
    if outputs is not None:
        span.set_outputs(outputs)
    if attributes:
        if hasattr(span, "set_attributes"):
            span.set_attributes(attributes)
        else:
            for k, v in attributes.items():
                span.set_attribute(k, v)


def record_vlm_span_outputs(
    span: Any,
    result: Any,
    raw_text: str,
    model_name: str,
    provider: str,
) -> None:
    """Record standardized VLM prediction outputs and token-usage attributes on an LLM span."""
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
            "mlflow.llm.model": model_name,
            "mlflow.llm.provider": provider,
            "mlflow.chat.tokenUsage": {
                "input_tokens": int(result.prompt_tokens),
                "output_tokens": int(result.completion_tokens),
                "total_tokens": int(result.prompt_tokens + result.completion_tokens),
            },
        },
    )


def update_trace_preview(
    request_preview: Optional[str] = None,
    response_preview: Optional[str] = None,
    tags: Optional[Dict[str, str]] = None,
) -> None:
    """Set readable request/response previews on the current active MLflow trace."""
    if not is_tracing_enabled():
        return
    assert _ACTIVE_CLIENT is not None
    if not hasattr(_ACTIVE_CLIENT, "update_current_trace"):
        return

    kwargs: Dict[str, Any] = {}
    if request_preview is not None:
        kwargs["request_preview"] = request_preview
    if response_preview is not None:
        kwargs["response_preview"] = response_preview
    if tags:
        kwargs["tags"] = tags
    if kwargs:
        try:
            _ACTIVE_CLIENT.update_current_trace(**kwargs)
        except Exception:
            pass


def get_last_trace_id() -> Optional[str]:
    """Return the most recently created MLflow trace ID in this process."""
    if not is_tracing_enabled():
        return None
    assert _ACTIVE_CLIENT is not None
    if hasattr(_ACTIVE_CLIENT, "get_last_active_trace_id"):
        return _ACTIVE_CLIENT.get_last_active_trace_id()
    return None


def flush_traces() -> None:
    """Flush async MLflow trace export buffers if supported."""
    if not is_tracing_enabled():
        return
    assert _ACTIVE_CLIENT is not None
    if hasattr(_ACTIVE_CLIENT, "flush_trace_async_logging"):
        _ACTIVE_CLIENT.flush_trace_async_logging()
