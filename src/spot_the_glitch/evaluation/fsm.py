"""Deterministic Finite State Machine (FSM) for the Automated Visual QA Test Oracle.

Models the two-tier verification lifecycle (lightweight CLIP screening -> VLM escalation ->
4-category taxonomy classification -> alert-fatigue confidence gating) used in UISE 2027.
"""

from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Dict, List, Optional, Set, Tuple

from spot_the_glitch.analysis.taxonomy import GlitchCategory
from spot_the_glitch.datasets.base import GlitchSample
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
    (OracleState.RUNNING_CLIP_PROBE, OracleEvent.CLIP_AMBIGUOUS_OR_ANOMALY): OracleState.ESCALATING_TO_VLM,
    (OracleState.ESCALATING_TO_VLM, OracleEvent.VLM_CONFIRMED_CLEAN): OracleState.VERIFIED_CLEAN,
    (OracleState.ESCALATING_TO_VLM, OracleEvent.VLM_DETECTED_ANOMALY): OracleState.CLASSIFYING_TAXONOMY,
    (OracleState.ESCALATING_TO_VLM, OracleEvent.VLM_ERROR): OracleState.QUARANTINED_ERROR,
    (OracleState.CLASSIFYING_TAXONOMY, OracleEvent.TAXONOMY_CONFIRMED): OracleState.FLAGGED_GLITCH,
    (OracleState.CLASSIFYING_TAXONOMY, OracleEvent.ALERT_FATIGUE_SUPPRESSED): OracleState.SUPPRESSED_ALERT,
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

    def trigger(self, event: OracleEvent, sample_id: Optional[str] = None, **metadata: Any) -> OracleState:
        """Execute a deterministic transition for the given event or raise InvalidStateTransitionError."""
        key = (self._state, event)
        if key not in TRANSITION_TABLE:
            raise InvalidStateTransitionError(
                f"Illegal FSM transition: cannot trigger event '{event.value}' from state '{self._state.value}'."
            )

        next_state = TRANSITION_TABLE[key]
        if sample_id is not None:
            self._current_sample_id = sample_id

        if event == OracleEvent.RESET:
            self._state = OracleState.IDLE
            self._current_sample_id = None
            self._history.clear()
            return self._state

        record = TransitionRecord(
            source_state=self._state,
            event=event,
            target_state=next_state,
            sample_id=self._current_sample_id,
            metadata=metadata,
        )
        self._history.append(record)
        self._state = next_state
        return self._state

    def process_sample(
        self,
        sample: GlitchSample,
        detector: BaseGlitchDetector,
        clip_clean_threshold: float = 0.90,
    ) -> Tuple[OracleState, List[TransitionRecord]]:
        """Run a GlitchSample end-to-end through the FSM and return (terminal_state, transition_trace)."""
        if self._state != OracleState.IDLE:
            if self.is_terminal:
                self.trigger(OracleEvent.RESET)
            else:
                self._state = OracleState.IDLE
                self._history.clear()

        self.trigger(OracleEvent.LOAD_FRAME, sample_id=sample.sample_id)

        try:
            img = sample.load_image()
            if img is None:
                raise ValueError("Loaded image is None")
            self.trigger(OracleEvent.FRAME_VALID, resolution=img.size)
        except Exception as exc:
            self.trigger(OracleEvent.FRAME_CORRUPT, reason=str(exc))
            return self._state, self.history

        try:
            pred = detector.predict(sample)
        except Exception as exc:
            self.trigger(OracleEvent.CLIP_AMBIGUOUS_OR_ANOMALY)
            self.trigger(OracleEvent.VLM_ERROR, reason=str(exc))
            return self._state, self.history

        if not pred.is_glitched and pred.confidence >= clip_clean_threshold:
            self.trigger(OracleEvent.CLIP_CONFIDENT_CLEAN, confidence=pred.confidence)
            return self._state, self.history

        self.trigger(OracleEvent.CLIP_AMBIGUOUS_OR_ANOMALY, confidence=pred.confidence)

        if not pred.is_glitched:
            self.trigger(OracleEvent.VLM_CONFIRMED_CLEAN, confidence=pred.confidence)
            return self._state, self.history

        self.trigger(
            OracleEvent.VLM_DETECTED_ANOMALY,
            confidence=pred.confidence,
            predicted_type=pred.predicted_type.value,
        )

        if pred.confidence >= self.min_alert_confidence and pred.predicted_type != GlitchCategory.CLEAN:
            self.trigger(
                OracleEvent.TAXONOMY_CONFIRMED,
                glitch_type=pred.predicted_type.value,
                confidence=pred.confidence,
            )
        else:
            self.trigger(
                OracleEvent.ALERT_FATIGUE_SUPPRESSED,
                confidence=pred.confidence,
                threshold=self.min_alert_confidence,
            )

        return self._state, self.history
