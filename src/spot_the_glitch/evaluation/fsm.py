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
        self, event: OracleEvent, sample_id: Optional[str] = None, **metadata: Any
    ) -> OracleState:
        """Execute a deterministic transition for the given event or raise InvalidStateTransitionError.

        TODO (Issue #6 - FSM Transition Engine):
            Requirements:
            - Validate `(current_state, event)` against `TRANSITION_TABLE`; raise
              `InvalidStateTransitionError` on illegal transitions.
            - Update the current sample ID when `sample_id` is provided.
            - On a reset event, restore `IDLE` state, clear the sample ID, and
              clear transition history.
            - Otherwise, record a `TransitionRecord` in history and advance to the
              next state.
            - Return the resulting `OracleState`.
        """
        raise NotImplementedError("TODO (Issue #6): Implement VisualQAOracleFSM.trigger")

    def process_sample(
        self,
        sample: GlitchSample,
        detector: BaseGlitchDetector,
        clip_clean_threshold: float = 0.90,
    ) -> Tuple[OracleState, List[TransitionRecord]]:
        """Run a GlitchSample end-to-end through the two-tier FSM and return (terminal_state, transition_trace).

        TODO (Issue #6 - Two-Tier QA Oracle & Alert-Fatigue Guard):
            Requirements:
            - Start from `IDLE` and load the sample image safely (routing corrupt
              or unreadable frames to the error terminal state).
            - Run `detector.predict(sample)` safely (routing detector failures
              through the VLM error path).
            - Stage 1 fast-path: accept clean predictions meeting `clip_clean_threshold`
              without escalating to Stage 2.
            - Stage 2 escalation: confirm clean frames or classify detected glitches
              using the alert-fatigue confidence threshold and non-clean category guard.
            - Return `(terminal_state, transition_history)`.
        """
        _ = GlitchCategory.CLEAN
        raise NotImplementedError("TODO (Issue #6): Implement VisualQAOracleFSM.process_sample")
