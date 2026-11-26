"""Deterministic Finite State Machine (FSM) for the Automated Visual QA Test Oracle.

Models the two-tier verification lifecycle (lightweight CLIP screening -> VLM escalation ->
4-category taxonomy classification -> alert-fatigue confidence gating) used in UISE 2027.
"""

from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Dict, List, Optional, Set, Tuple

from spot_the_glitch.analysis.taxonomy import GlitchCategory
from spot_the_glitch.datasets.base import GlitchSample
from spot_the_glitch.evaluation.mlflow_tracing import (
    set_span_io,
    start_trace_span,
    update_trace_preview,
)
from spot_the_glitch.models.base import BaseGlitchDetector


class OracleState(str, Enum):
    """States of the Automated Visual QA Test Oracle Finite State Machine."""

    IDLE = "IDLE"
    INGESTING_FRAME = "INGESTING_FRAME"
    RUNNING_CLIP_PROBE = "RUNNING_CLIP_PROBE"
    ESCALATING_TO_VLM = "ESCALATING_TO_VLM"
    CLASSIFYING_TAXONOMY = "CLASSIFYING_TAXONOMY"
    SUPPRESSED_ALERT = "SUPPRESSED_ALERT"
    FLAGGED_GLITCH = "FLAGGED_GLITCH"
    VERIFIED_CLEAN = "VERIFIED_CLEAN"
    QUARANTINED_ERROR = "QUARANTINED_ERROR"


class OracleEvent(str, Enum):
    """Events driving transitions in the Automated Visual QA Test Oracle FSM."""

    LOAD_FRAME = "LOAD_FRAME"
    FRAME_VALID = "FRAME_VALID"
    FRAME_CORRUPT = "FRAME_CORRUPT"
    CLIP_CONFIDENT_CLEAN = "CLIP_CONFIDENT_CLEAN"
    CLIP_AMBIGUOUS_OR_ANOMALY = "CLIP_AMBIGUOUS_OR_ANOMALY"
    VLM_CONFIRMED_CLEAN = "VLM_CONFIRMED_CLEAN"
    VLM_DETECTED_ANOMALY = "VLM_DETECTED_ANOMALY"
    VLM_ERROR = "VLM_ERROR"
    TAXONOMY_CONFIRMED = "TAXONOMY_CONFIRMED"
    ALERT_FATIGUE_SUPPRESSED = "ALERT_FATIGUE_SUPPRESSED"
    RESET = "RESET"


TERMINAL_STATES: Set[OracleState] = {
    OracleState.VERIFIED_CLEAN,
    OracleState.FLAGGED_GLITCH,
    OracleState.SUPPRESSED_ALERT,
    OracleState.QUARANTINED_ERROR,
}

TRANSITION_TABLE: Dict[Tuple[OracleState, OracleEvent], OracleState] = {
    (OracleState.IDLE, OracleEvent.LOAD_FRAME): OracleState.INGESTING_FRAME,
    (OracleState.INGESTING_FRAME, OracleEvent.FRAME_VALID): OracleState.RUNNING_CLIP_PROBE,
    (OracleState.INGESTING_FRAME, OracleEvent.FRAME_CORRUPT): OracleState.QUARANTINED_ERROR,
    (OracleState.RUNNING_CLIP_PROBE, OracleEvent.CLIP_CONFIDENT_CLEAN): OracleState.VERIFIED_CLEAN,
    (
        OracleState.RUNNING_CLIP_PROBE,
        OracleEvent.CLIP_AMBIGUOUS_OR_ANOMALY,
    ): OracleState.ESCALATING_TO_VLM,
    (OracleState.ESCALATING_TO_VLM, OracleEvent.VLM_CONFIRMED_CLEAN): OracleState.VERIFIED_CLEAN,
    (
        OracleState.ESCALATING_TO_VLM,
        OracleEvent.VLM_DETECTED_ANOMALY,
    ): OracleState.CLASSIFYING_TAXONOMY,
    (OracleState.ESCALATING_TO_VLM, OracleEvent.VLM_ERROR): OracleState.QUARANTINED_ERROR,
    (OracleState.CLASSIFYING_TAXONOMY, OracleEvent.TAXONOMY_CONFIRMED): OracleState.FLAGGED_GLITCH,
    (
        OracleState.CLASSIFYING_TAXONOMY,
        OracleEvent.ALERT_FATIGUE_SUPPRESSED,
    ): OracleState.SUPPRESSED_ALERT,
    (OracleState.VERIFIED_CLEAN, OracleEvent.RESET): OracleState.IDLE,
    (OracleState.FLAGGED_GLITCH, OracleEvent.RESET): OracleState.IDLE,
    (OracleState.SUPPRESSED_ALERT, OracleEvent.RESET): OracleState.IDLE,
    (OracleState.QUARANTINED_ERROR, OracleEvent.RESET): OracleState.IDLE,
}


class InvalidStateTransitionError(RuntimeError):
    """Raised when an event is not permitted from the current FSM state."""


@dataclass
class TransitionRecord:
    """Immutable audit record of a state transition inside the Visual QA Oracle FSM."""

    source_state: OracleState
    event: OracleEvent
    target_state: OracleState
    sample_id: Optional[str] = None
    metadata: Dict[str, Any] = field(default_factory=dict)


class VisualQAOracleFSM:
    """Deterministic Finite State Machine governing automated gameplay visual QA triage."""

    def __init__(self, min_alert_confidence: float = 0.75):
        self.min_alert_confidence = min_alert_confidence
        self._state: OracleState = OracleState.IDLE
        self._current_sample_id: Optional[str] = None
        self._history: List[TransitionRecord] = []

    @property
    def state(self) -> OracleState:
        """Current state of the FSM."""
        return self._state

    @property
    def is_terminal(self) -> bool:
        """Return True if the FSM is currently in a terminal decision state."""
        return self._state in TERMINAL_STATES

    @property
    def history(self) -> List[TransitionRecord]:
        """List of transition records since the last reset."""
        return list(self._history)

    def trigger(
        self,
        event: OracleEvent,
        sample_id: Optional[str] = None,
        **metadata: Any
        ) -> OracleState:

        """Execute a deterministic transition for the given event or raise InvalidStateTransitionError.

        Looks up (current_state, event) in TRANSITION_TABLE, records the move in history,
        and returns the new state. RESET returns to IDLE and clears the sample ID and history.
        """
        transition_key = (self._state, event)

        if transition_key not in TRANSITION_TABLE:
            raise InvalidStateTransitionError(
                f"Illegal transition: event {event.value} is not allowed from state {self._state.value}"
            )

        next_state = TRANSITION_TABLE[transition_key]

        if sample_id is not None:
            self._current_sample_id = sample_id

        if event == OracleEvent.RESET:
            self._state = next_state
            self._current_sample_id = None
            self._history = []
            return self._state

        self._history.append(
            TransitionRecord(
                source_state=self._state,
                event=event,
                target_state=next_state,
                sample_id=self._current_sample_id,
                metadata=dict(metadata),
            )
        )

        self._state = next_state
        return self._state

    def process_sample(
        self,
        sample: GlitchSample,
        detector: BaseGlitchDetector,
        clip_clean_threshold: float = 0.90,
        vlm_detector: Optional[BaseGlitchDetector] = None,
    ) -> Tuple[OracleState, List[TransitionRecord]]:
        """Run a GlitchSample end-to-end through the two-tier FSM and return (terminal_state, transition_trace).

        Stage 1 (`detector`, e.g. the CLIP probe) accepts confident-clean predictions immediately;
        everything else is escalated to Stage 2 (`vlm_detector`), which confirms clean frames,
        flags confident glitches, and suppresses low-confidence alerts (alert-fatigue guard).
        If `vlm_detector` is None, the Stage 1 prediction is reused for Stage 2 (single-detector
        mode). Corrupt frames and Stage 2 failures are quarantined.
        """
        with start_trace_span("visual_qa_oracle_fsm", span_type="CHAIN") as root_span:
            set_span_io(
                root_span,
                inputs={
                    "sample_id": sample.sample_id,
                    "image_path": str(sample.image_path),
                    "has_reference": sample.reference_image_path is not None,
                    "ground_truth_glitched": bool(sample.is_glitched),
                    "ground_truth_category": sample.glitch_type.value,
                    "stage1_model": detector.model_name,
                    "stage2_model": vlm_detector.model_name if vlm_detector else detector.model_name,
                    "clip_clean_threshold": clip_clean_threshold,
                    "min_alert_confidence": self.min_alert_confidence,
                },
            )
            req_preview = (
                f"sample={sample.sample_id} (gt={'GLITCH' if sample.is_glitched else 'CLEAN'}: "
                f"{sample.glitch_type.value})"
            )
            update_trace_preview(request_preview=req_preview)
            terminal_state, trace_history = self._process_sample_impl(
                sample=sample,
                detector=detector,
                clip_clean_threshold=clip_clean_threshold,
                vlm_detector=vlm_detector,
            )
            escalated = any(
                r.event == OracleEvent.CLIP_AMBIGUOUS_OR_ANOMALY for r in trace_history
            )
            set_span_io(
                root_span,
                outputs={
                    "terminal_state": terminal_state.value,
                    "escalated_to_vlm": escalated,
                    "transitions": [
                        f"{r.source_state.value}--[{r.event.value}]-->{r.target_state.value}"
                        for r in trace_history
                    ],
                },
            )
            update_trace_preview(
                request_preview=req_preview,
                response_preview=(
                    f"{terminal_state.value} (escalated={escalated}, steps={len(trace_history)})"
                ),
            )
            return terminal_state, trace_history

    def _process_sample_impl(
        self,
        sample: GlitchSample,
        detector: BaseGlitchDetector,
        clip_clean_threshold: float,
        vlm_detector: Optional[BaseGlitchDetector],
    ) -> Tuple[OracleState, List[TransitionRecord]]:
        if self._state in TERMINAL_STATES:
            self.trigger(OracleEvent.RESET)
        elif self._state != OracleState.IDLE:
            self._state = OracleState.IDLE
            self._current_sample_id = None
            self._history = []

        self.trigger(OracleEvent.LOAD_FRAME, sample_id=sample.sample_id)

        try:
            sample.load_image()
        except Exception as load_error:
            self.trigger(OracleEvent.FRAME_CORRUPT, reason=f"{type(load_error).__name__}: {load_error}")
            return self._state, self.history

        self.trigger(OracleEvent.FRAME_VALID)

        try:
            stage1_prediction = detector.predict(sample)
        except Exception as stage1_error:
            stage1_prediction = None
            stage1_failure = f"{type(stage1_error).__name__}: {stage1_error}"

        if (stage1_prediction is not None and not stage1_prediction.is_glitched and stage1_prediction.confidence >= clip_clean_threshold):
            self.trigger(OracleEvent.CLIP_CONFIDENT_CLEAN, confidence=stage1_prediction.confidence)
            return self._state, self.history

        if stage1_prediction is not None:
            self.trigger(OracleEvent.CLIP_AMBIGUOUS_OR_ANOMALY, confidence=stage1_prediction.confidence)
        else:
            self.trigger(OracleEvent.CLIP_AMBIGUOUS_OR_ANOMALY, reason=stage1_failure)
        try:
            if vlm_detector is not None:
                stage2_prediction = vlm_detector.predict(sample)
            elif stage1_prediction is not None:
                stage2_prediction = stage1_prediction
            else:
                raise RuntimeError(f"Stage 1 detector failed and no VLM is configured ({stage1_failure})")
        except Exception as stage2_error:
            self.trigger(OracleEvent.VLM_ERROR, reason=f"{type(stage2_error).__name__}: {stage2_error}")
            return self._state, self.history

        if not stage2_prediction.is_glitched:
            self.trigger(OracleEvent.VLM_CONFIRMED_CLEAN, confidence=stage2_prediction.confidence)
            return self._state, self.history

        self.trigger(OracleEvent.VLM_DETECTED_ANOMALY, confidence=stage2_prediction.confidence)

        is_confident_alert = stage2_prediction.confidence >= self.min_alert_confidence
        has_glitch_category = stage2_prediction.predicted_type != GlitchCategory.CLEAN

        if is_confident_alert and has_glitch_category:
            self.trigger(
                OracleEvent.TAXONOMY_CONFIRMED,
                confidence=stage2_prediction.confidence,
                glitch_type=stage2_prediction.predicted_type.value,
            )
        else:
            self.trigger(OracleEvent.ALERT_FATIGUE_SUPPRESSED, confidence=stage2_prediction.confidence)

        return self._state, self.history
