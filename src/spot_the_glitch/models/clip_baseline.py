"""Lightweight CLIP Baseline and Linear Probe for game glitch detection."""

import random  
import time  
from pathlib import Path
from typing import Any, Dict, List, Optional, Union

import numpy as np
from PIL import Image
from sklearn.linear_model import LogisticRegression

from spot_the_glitch.analysis.taxonomy import GlitchCategory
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

        Uses the HuggingFace CLIP vision encoder + projection when available,
        otherwise a deterministic offline descriptor so tests run without weights.
        """
        img = load_image(image)

        if self._try_init_hf_clip():
            import torch

            model_inputs = self._hf_processor(images=img, return_tensors="pt")
            model_inputs = {
                input_name: input_tensor.to(self._device)
                for input_name, input_tensor in model_inputs.items()
            }
            
            with torch.no_grad():
                vision_outputs = self._hf_model.vision_model(**model_inputs)
                pooled_output = vision_outputs.pooler_output  
                image_embedding = self._hf_model.visual_projection(pooled_output)  
                
            feature_vector = image_embedding[0].cpu().numpy().astype(np.float32)
        else:
            # No CLIP available
            feature_vector = self._offline_descriptor(img)

        vector_length = float(np.linalg.norm(feature_vector))
        
        if vector_length > 0.0:
            feature_vector = feature_vector / vector_length
            
        return feature_vector.astype(np.float32)

    @staticmethod
    def _offline_descriptor(img: Image.Image) -> np.ndarray:
        """Deterministic 512-dim fallback (256 thumbnail pixels + 256-bin brightness histogram)."""
        grayscale_image = img.convert("L")

        thumbnail = grayscale_image.resize((16, 16))
        thumbnail_pixels = np.asarray(thumbnail, dtype=np.float32).flatten() / 255.0

        brightness_histogram = np.asarray(grayscale_image.histogram(), dtype=np.float32)
        total_pixel_count = max(1.0, float(brightness_histogram.sum()))
        brightness_histogram = brightness_histogram / total_pixel_count

        return np.concatenate([thumbnail_pixels, brightness_histogram])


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
        """Fit a LogisticRegression linear probe on a stratified fraction of the training samples.

        Takes at least one glitched and one clean sample so the probe always sees both classes.
        Returns training sample count, split ratio, and training time.
        """

        start_time = time.perf_counter()
        self.train_split_ratio = train_split
        random_generator = random.Random(self.random_seed)

        glitched_samples = [sample for sample in train_samples if sample.is_glitched]
        clean_samples = [sample for sample in train_samples if not sample.is_glitched]

        selected_samples: List[GlitchSample] = []
        
        for class_samples in (glitched_samples, clean_samples):
            
            if not class_samples:
                continue
            
            shuffled_samples = list(class_samples)
            random_generator.shuffle(shuffled_samples)
            
            samples_to_take = max(1, round(len(shuffled_samples) * train_split))
            selected_samples.extend(shuffled_samples[:samples_to_take])

        # 1 = glitched, 0 = clean
        labels = np.array([int(sample.is_glitched) for sample in selected_samples])
       
        if len(set(labels.tolist())) < 2:
            raise ValueError("Linear probe needs at least one glitched and one clean training sample.")

        feature_matrix = np.stack(
            [self.feature_extractor.extract_features(sample.image_path) for sample in selected_samples]
        )

        self.classifier = LogisticRegression(
            C=self.c_param,
            max_iter=1000,
            random_state=self.random_seed,
        )

        self.classifier.fit(feature_matrix, labels)
        self.is_trained = True
        end_time = time.perf_counter()

        return {
            "training_samples": len(selected_samples),
            "split_ratio": train_split,
            "training_time_sec": round(end_time - start_time, 4),
        }

    def predict(self, sample: GlitchSample) -> PredictionResult:
        """Predict whether a gameplay frame is glitched using the trained linear probe.

        Thresholds the glitch probability at 0.5; confidence is the probability of the
        predicted class. Returns a neutral "clean" result if the probe is untrained.
        """
        
        start_time = time.perf_counter()
        
        feature_vector = self.feature_extractor.extract_features(sample.image_path)

        if self.is_trained and self.classifier is not None:
            
            glitch_probability = float(
                self.classifier.predict_proba(feature_vector.reshape(1, -1))[0, 1]
            )
           
            is_glitched = glitch_probability >= 0.5
            confidence = glitch_probability if is_glitched else 1.0 - glitch_probability
            explanation = f"Linear probe glitch probability: {glitch_probability:.3f}"
            
        else:
            is_glitched = False
            confidence = 0.5
            explanation = "Linear probe not trained; returning uninformative default."

        latency_ms = (time.perf_counter() - start_time) * 1000.0

        return PredictionResult(
            sample_id=sample.sample_id,
            is_glitched=bool(is_glitched),
            confidence=float(confidence),
            # The probe can't tell glitch types apart, so glitched -> OTHER, clean -> CLEAN
            predicted_type=GlitchCategory.OTHER if is_glitched else GlitchCategory.CLEAN,
            explanation=explanation,
            latency_ms=latency_ms,
        )
