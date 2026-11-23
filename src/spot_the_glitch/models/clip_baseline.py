"""Lightweight CLIP Baseline and Linear Probe for game glitch detection."""

from pathlib import Path
from typing import Any, Dict, List, Optional, Union

import numpy as np
from PIL import Image
from sklearn.linear_model import LogisticRegression

from spot_the_glitch.datasets.base import GlitchSample
from spot_the_glitch.models.base import BaseGlitchDetector, PredictionResult
from spot_the_glitch.utils.image_utils import load_image


class CLIPFeatureExtractor:
    """Extracts normalized visual embeddings from game screenshots."""

    def __init__(self, model_name: str = "openai/clip-vit-base-patch32", device: str = "auto"):
        self.model_name = model_name
        self.device = device
        self._hf_model = None
        self._hf_processor = None
        self._initialized = False

    def _try_init_hf_clip(self) -> bool:
        """Attempt to load HuggingFace transformers CLIP."""
        if self._initialized:
            return self._hf_model is not None
        try:
            import torch
            from transformers import CLIPModel, CLIPProcessor

            dev = (
                "mps"
                if (self.device == "auto" and torch.backends.mps.is_available())
                else ("cuda" if torch.cuda.is_available() else "cpu")
            )
            self._hf_processor = CLIPProcessor.from_pretrained(self.model_name)
            self._hf_model = CLIPModel.from_pretrained(self.model_name).to(dev)
            self._hf_model.eval()
            self._device = dev
            self._initialized = True
            return True
        except Exception:
            self._initialized = True
            return False

    def extract_features(self, image: Union[Image.Image, Path, str]) -> np.ndarray:
        """Extract a 512-dim L2-normalized feature vector for an image.

        TODO (Issue #2 - RQ1 CLIP Feature Extraction):
            Requirements:
            - Load the input image and return a 1D, L2-normalized `float32` numpy
              array of shape `(512,)`.
            - Use the HuggingFace CLIP vision encoder when available.
            - Otherwise fall back to a deterministic offline spatial visual
              descriptor so unit tests run without downloading model weights.
        """
        _ = load_image(image)
        raise NotImplementedError(
            "TODO (Issue #2): Implement CLIPFeatureExtractor.extract_features"
        )


class CLIPLinearProbeDetector(BaseGlitchDetector):
    """Lightweight baseline: extracts CLIP embeddings and trains a linear probe on a small split."""

    def __init__(
        self,
        model_name: str = "openai/clip-vit-base-patch32",
        c_param: float = 1.0,
        random_seed: int = 42,
    ):
        super().__init__(model_name=f"clip-linear-probe({model_name})")
        self.feature_extractor = CLIPFeatureExtractor(model_name=model_name)
        self.c_param = c_param
        self.random_seed = random_seed
        self.classifier: Optional[LogisticRegression] = None
        self.is_trained = False
        self.train_split_ratio: float = 0.0

    def fit(self, train_samples: List[GlitchSample], train_split: float = 1.0) -> Dict[str, Any]:
        """Fit a regularized LogisticRegression linear probe on a small fraction of training samples.

        TODO (Issue #2 - RQ1 Linear Probe Training):
            Requirements:
            - Record `train_split_ratio`, select a stratified subset of `train_samples`
              (minimum 2 samples representing both classes when available).
            - Build the `(N, 512)` feature matrix and binary labels, fit `self.classifier`,
              and mark `self.is_trained = True`.
            - Return a dict with `"training_samples"`, `"split_ratio"`, and `"training_time_sec"`.
        """
        raise NotImplementedError("TODO (Issue #2): Implement CLIPLinearProbeDetector.fit")

    def predict(self, sample: GlitchSample) -> PredictionResult:
        """Predict whether a gameplay frame is glitched using the trained linear probe.

        TODO (Issue #2 - RQ1 Linear Probe Inference):
            Requirements:
            - Extract the image feature vector and predict glitch probability
              (or use a safe fallback when the probe has not been trained).
            - Threshold at `0.5` to set `is_glitched` and class confidence.
            - Return a populated `PredictionResult`.
        """
        raise NotImplementedError("TODO (Issue #2): Implement CLIPLinearProbeDetector.predict")
