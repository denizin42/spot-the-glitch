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
            1. Load the image with `img = load_image(image)`.
            2. If `self._try_init_hf_clip()` is True:
               - Pass `img` through `self._hf_processor(images=img, return_tensors="pt")`
               - Extract `self._hf_model.get_image_features(**inputs)` under `torch.no_grad()`
               - L2-normalize the embedding (`feats / feats.norm(dim=-1, keepdim=True)`) and return a 1D `float32` numpy array of shape `(512,)`.
            3. Offline Fallback (for fast CI/unit tests when weights aren't cached):
               - Resize `img` to `(64, 64)`, compute spatial 4x4 patch color means, stds, and x/y gradients,
                 project/tile to 512 dimensions, L2-normalize (`np.linalg.norm(vec) == 1.0`), and return as `float32`.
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
            1. Record `self.train_split_ratio = train_split`.
            2. Select a stratified subset of `train_samples` according to `train_split` (minimum 2 samples,
               ensuring both clean `0` and glitched `1` classes are represented).
            3. Build feature matrix `X_train` of shape `(N, 512)` using `self.feature_extractor.extract_features`
               and binary target vector `y_train` (`1` if `s.is_glitched` else `0`).
            4. Fit `LogisticRegression(C=self.c_param, random_state=self.random_seed, max_iter=1000, solver="liblinear")`.
            5. Set `self.is_trained = True` and return a metadata dict with keys:
               `{"training_samples": ..., "split_ratio": train_split, "training_time_sec": ...}`.
        """
        raise NotImplementedError("TODO (Issue #2): Implement CLIPLinearProbeDetector.fit")

    def predict(self, sample: GlitchSample) -> PredictionResult:
        """Predict whether a gameplay frame is glitched using the trained linear probe.

        TODO (Issue #2 - RQ1 Linear Probe Inference):
            1. Extract the `(1, 512)` feature vector for `sample.image_path`.
            2. Compute `prob_glitched = P(y=1 | x)` using `self.classifier.predict_proba(feat)[0][1]`
               (or a zero-shot fallback if `not self.is_trained`).
            3. Threshold `is_glitched = prob_glitched >= 0.5` and compute confidence
               (`prob_glitched` if `is_glitched` else `1.0 - prob_glitched`).
            4. Return a `PredictionResult` with `sample_id`, `is_glitched`, `confidence`, `predicted_type`,
               `explanation`, `latency_ms`, `prompt_tokens=0`, `completion_tokens=0`, and `metadata`.
        """
        raise NotImplementedError("TODO (Issue #2): Implement CLIPLinearProbeDetector.predict")
