"""Deterministic Mock VLM for offline development, dry-runs, and CI testing."""

import time
import zlib

from spot_the_glitch.analysis.taxonomy import GlitchCategory
from spot_the_glitch.datasets.base import GlitchSample
from spot_the_glitch.models.base import BaseGlitchDetector, PredictionResult


class MockVLMDetector(BaseGlitchDetector):
    """Offline mock VLM detector simulating zero-shot and few-shot inference."""

    def __init__(
        self,
        model_name: str = "mock-vlm",
        accuracy_target: float = 0.85,
        paradigm: str = "zero-shot",
    ):
        super().__init__(model_name=model_name)
        self.accuracy_target = accuracy_target
        self.paradigm = paradigm

    def predict(self, sample: GlitchSample) -> PredictionResult:
        t0 = time.time()

        # Deterministic simulation based on sample attributes and paradigm
        simulated_accuracy_by_type = {
            GlitchCategory.TEXTURE: 0.95,
            GlitchCategory.UI: 0.90,
            GlitchCategory.ANIMATION_POSE: 0.80,
            GlitchCategory.CLIPPING: 0.65,  # Subtle clipping has lower VLM recall
            GlitchCategory.CLEAN: 0.92,
            GlitchCategory.OTHER: 0.70,
        }

        norm_paradigm = self.paradigm.lower().replace("_", "-")
        if "ref" in norm_paradigm:
            boost, prompt_tokens, completion_tokens = 0.07, 850, 110
        elif "few" in norm_paradigm:
            boost, prompt_tokens, completion_tokens = 0.04, 680, 130
        else:
            boost, prompt_tokens, completion_tokens = 0.0, 420, 85

        prob_success = min(0.99, simulated_accuracy_by_type.get(sample.glitch_type, 0.80) + boost)

        # Process-independent deterministic hash
        h = zlib.crc32(sample.sample_id.encode("utf-8")) % 100
        is_correct = (h / 100.0) < prob_success

        if is_correct:
            pred_glitched = sample.is_glitched
            pred_type = sample.glitch_type if sample.is_glitched else GlitchCategory.CLEAN
            explanation = (
                f"Correctly classified {sample.glitch_type.value} glitch with high visual salience."
            )
        else:
            # Failure mode
            pred_glitched = not sample.is_glitched
            pred_type = GlitchCategory.CLEAN if sample.is_glitched else GlitchCategory.CLIPPING
            explanation = "Missed anomaly or hallucinated glitch on clean geometry."

        elapsed_ms = (time.time() - t0) * 1000.0 + 45.0  # Simulated latency

        return PredictionResult(
            sample_id=sample.sample_id,
            is_glitched=pred_glitched,
            confidence=0.88,
            predicted_type=pred_type,
            explanation=explanation,
            latency_ms=elapsed_ms,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            metadata={"simulated": True, "paradigm": self.paradigm},
        )
