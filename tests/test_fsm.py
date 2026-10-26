"""Finite State Machine (FSM) tests for the Automated Visual QA Test Oracle."""

import pytest

from spot_the_glitch.analysis.taxonomy import GlitchCategory
from spot_the_glitch.datasets.registry import get_dataset
from spot_the_glitch.evaluation.fsm import (
    InvalidStateTransitionError,
    OracleEvent,
    OracleState,
    VisualQAOracleFSM,
)
from spot_the_glitch.models.vlm_mock import MockVLMDetector


def test_fsm_initial_state_is_idle():
    fsm = VisualQAOracleFSM()
    assert fsm.state == OracleState.IDLE
    assert not fsm.is_terminal
    assert len(fsm.history) == 0


def test_fsm_valid_clean_fast_path_via_clip():
    fsm = VisualQAOracleFSM()
    fsm.trigger(OracleEvent.LOAD_FRAME, sample_id="clean_01")
    assert fsm.state == OracleState.INGESTING_FRAME

    fsm.trigger(OracleEvent.FRAME_VALID)
    assert fsm.state == OracleState.RUNNING_CLIP_PROBE

    fsm.trigger(OracleEvent.CLIP_CONFIDENT_CLEAN, confidence=0.96)
    assert fsm.state == OracleState.VERIFIED_CLEAN
    assert fsm.is_terminal
    assert [step.target_state for step in fsm.history] == [
        OracleState.INGESTING_FRAME,
        OracleState.RUNNING_CLIP_PROBE,
        OracleState.VERIFIED_CLEAN,
    ]


def test_fsm_vlm_escalation_and_taxonomy_flag_path():
    fsm = VisualQAOracleFSM()
    fsm.trigger(OracleEvent.LOAD_FRAME, sample_id="glitch_clipping_01")
    fsm.trigger(OracleEvent.FRAME_VALID)
    fsm.trigger(OracleEvent.CLIP_AMBIGUOUS_OR_ANOMALY, confidence=0.61)
    assert fsm.state == OracleState.ESCALATING_TO_VLM

    fsm.trigger(OracleEvent.VLM_DETECTED_ANOMALY, confidence=0.91)
    assert fsm.state == OracleState.CLASSIFYING_TAXONOMY

    fsm.trigger(OracleEvent.TAXONOMY_CONFIRMED, glitch_type=GlitchCategory.CLIPPING.value)
    assert fsm.state == OracleState.FLAGGED_GLITCH
    assert fsm.is_terminal


def test_fsm_alert_fatigue_suppression_path():
    fsm = VisualQAOracleFSM(min_alert_confidence=0.80)
    fsm.trigger(OracleEvent.LOAD_FRAME, sample_id="clean_borderline_02")
    fsm.trigger(OracleEvent.FRAME_VALID)
    fsm.trigger(OracleEvent.CLIP_AMBIGUOUS_OR_ANOMALY)
    fsm.trigger(OracleEvent.VLM_DETECTED_ANOMALY, confidence=0.58)
    fsm.trigger(OracleEvent.ALERT_FATIGUE_SUPPRESSED, confidence=0.58)
    assert fsm.state == OracleState.SUPPRESSED_ALERT
    assert fsm.is_terminal


def test_fsm_corrupt_frame_and_vlm_error_quarantine():
    fsm = VisualQAOracleFSM()
    fsm.trigger(OracleEvent.LOAD_FRAME, sample_id="corrupt_frame")
    fsm.trigger(OracleEvent.FRAME_CORRUPT, reason="Missing image file")
    assert fsm.state == OracleState.QUARANTINED_ERROR
    assert fsm.is_terminal

    fsm.trigger(OracleEvent.RESET)
    assert fsm.state == OracleState.IDLE

    fsm.trigger(OracleEvent.LOAD_FRAME, sample_id="api_timeout_frame")
    fsm.trigger(OracleEvent.FRAME_VALID)
    fsm.trigger(OracleEvent.CLIP_AMBIGUOUS_OR_ANOMALY)
    fsm.trigger(OracleEvent.VLM_ERROR, reason="HTTP 503 timeout")
    assert fsm.state == OracleState.QUARANTINED_ERROR


def test_fsm_rejects_invalid_transitions():
    fsm = VisualQAOracleFSM()
    # Cannot classify taxonomy directly from IDLE
    with pytest.raises(InvalidStateTransitionError):
        fsm.trigger(OracleEvent.TAXONOMY_CONFIRMED)

    fsm.trigger(OracleEvent.LOAD_FRAME)
    # Cannot reset while in the middle of ingesting a frame
    with pytest.raises(InvalidStateTransitionError):
        fsm.trigger(OracleEvent.RESET)


def test_fsm_end_to_end_sample_processing_and_isolation():
    dataset = get_dataset("sample")
    detector = MockVLMDetector(accuracy_target=0.95)
    fsm = VisualQAOracleFSM(min_alert_confidence=0.75)

    clean_sample = next(s for s in dataset.samples if not s.is_glitched)
    glitch_sample = next(s for s in dataset.samples if s.glitch_type == GlitchCategory.TEXTURE)

    state_1, trace_1 = fsm.process_sample(clean_sample, detector=detector)
    assert state_1 in {OracleState.VERIFIED_CLEAN, OracleState.SUPPRESSED_ALERT}
    assert trace_1[0].sample_id == clean_sample.sample_id

    state_2, trace_2 = fsm.process_sample(glitch_sample, detector=detector)
    assert state_2 == OracleState.FLAGGED_GLITCH
    assert trace_2[0].sample_id == glitch_sample.sample_id
    # Ensure traces across sequential invocations are isolated
    assert trace_1[0].sample_id != trace_2[0].sample_id
