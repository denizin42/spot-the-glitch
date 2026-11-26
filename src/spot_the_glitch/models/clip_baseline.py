"""Lightweight CLIP Baseline and Linear Probe for game glitch detection."""

import hashlib
import os
import random
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

import numpy as np
from PIL import Image
from sklearn.linear_model import LogisticRegression

from spot_the_glitch.analysis.taxonomy import GlitchCategory
from spot_the_glitch.datasets.base import GlitchSample
from spot_the_glitch.evaluation.mlflow_tracing import set_span_io, start_trace_span
from spot_the_glitch.models.base import BaseGlitchDetector, PredictionResult
from spot_the_glitch.utils.image_utils import load_image

# Process-wide caches so HuggingFace weights load once and repeated image paths skip re-encoding
_HF_MODEL_CACHE: Dict[Tuple[str, str], Tuple[Any, Any, str]] = {}
_EMBEDDING_CACHE: Dict[str, np.ndarray] = {}


def _default_embedding_cache_dir() -> Path:
    base = Path(os.getenv("CACHE_DIR", "data/cache"))
    return base / "clip_embeddings"


class CLIPFeatureExtractor:
    """Extracts normalized visual embeddings from game screenshots."""

    def __init__(
        self,
        model_name: str = "openai/clip-vit-base-patch32",
        device: str = "auto",
        cache_dir: Optional[Union[Path, str]] = None,
    ):
        self.model_name = model_name
        self.device = device
        self.cache_dir: Optional[Path] = (
            Path(cache_dir) if cache_dir is not None else _default_embedding_cache_dir()
        )
        self._hf_model = None
        self._hf_processor = None
        self._device = "cpu"
        self._initialized = False

    def _try_init_hf_clip(self) -> bool:
        """Load HuggingFace transformers CLIP once per process, preferring local cache."""
        if self._initialized:
            return self._hf_model is not None

        cache_key = (self.model_name, self.device)
        if cache_key in _HF_MODEL_CACHE:
            self._hf_processor, self._hf_model, self._device = _HF_MODEL_CACHE[cache_key]
            self._initialized = True
            return True

        try:
            import torch
            from transformers import CLIPModel, CLIPProcessor

            dev = (
                "mps"
                if (self.device == "auto" and torch.backends.mps.is_available())
                else ("cuda" if torch.cuda.is_available() else "cpu")
            )
            try:
                processor = CLIPProcessor.from_pretrained(
                    self.model_name, local_files_only=True
                )
                model = CLIPModel.from_pretrained(self.model_name, local_files_only=True).to(dev)
            except Exception:
                processor = CLIPProcessor.from_pretrained(self.model_name)
                model = CLIPModel.from_pretrained(self.model_name).to(dev)

            model.eval()
            self._hf_processor = processor
            self._hf_model = model
            self._device = dev
            _HF_MODEL_CACHE[cache_key] = (processor, model, dev)
            self._initialized = True
            return True
        except Exception:
            self._initialized = True
            return False

    def _embedding_cache_key(
        self, image: Union[Image.Image, Path, str], backend: str
    ) -> Optional[str]:
        if isinstance(image, (Path, str)):
            path = Path(image)
            if path.is_file():
                st = path.stat()
                raw = f"{backend}|{self.model_name}|{path.resolve()}|{st.st_mtime_ns}|{st.st_size}"
                return hashlib.sha256(raw.encode("utf-8")).hexdigest()
        return None

    def extract_features(self, image: Union[Image.Image, Path, str]) -> np.ndarray:
        """Extract a 512-dim L2-normalized feature vector for an image.

        Uses the HuggingFace CLIP vision encoder + projection when available,
        otherwise a deterministic offline descriptor so tests run without weights.
        Results for file-backed images are cached in memory and on disk (`data/cache/clip_embeddings`).
        """
        use_hf = self._try_init_hf_clip()
        backend = "hf" if use_hf else "offline"
        emb_key = self._embedding_cache_key(image, backend)

        if emb_key is not None:
            if emb_key in _EMBEDDING_CACHE:
                return _EMBEDDING_CACHE[emb_key]
            if self.cache_dir is not None:
                disk_file = self.cache_dir / f"{emb_key}.npy"
                if disk_file.is_file():
                    try:
                        cached = np.load(disk_file).astype(np.float32)
                        _EMBEDDING_CACHE[emb_key] = cached
                        return cached
                    except Exception:
                        pass

        img = load_image(image)

        if use_hf:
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

        result = feature_vector.astype(np.float32)
        if emb_key is not None:
            _EMBEDDING_CACHE[emb_key] = result
            if self.cache_dir is not None:
                try:
                    self.cache_dir.mkdir(parents=True, exist_ok=True)
                    np.save(self.cache_dir / f"{emb_key}.npy", result)
                except OSError:
                    pass
        return result

    def extract_features_batch(
        self,
        images: List[Union[Image.Image, Path, str]],
        batch_size: int = 32,
    ) -> np.ndarray:
        """Extract an (N, 512) float32 matrix of L2-normalized embeddings using batched inference."""
        if not images:
            return np.empty((0, 512), dtype=np.float32)

        use_hf = self._try_init_hf_clip()
        backend = "hf" if use_hf else "offline"
        results: List[Optional[np.ndarray]] = [None] * len(images)
        missing_indices: List[int] = []
        missing_keys: List[Optional[str]] = []

        for idx, image in enumerate(images):
            emb_key = self._embedding_cache_key(image, backend)
            cached: Optional[np.ndarray] = None
            if emb_key is not None:
                if emb_key in _EMBEDDING_CACHE:
                    cached = _EMBEDDING_CACHE[emb_key]
                elif self.cache_dir is not None:
                    disk_file = self.cache_dir / f"{emb_key}.npy"
                    if disk_file.is_file():
                        try:
                            cached = np.load(disk_file).astype(np.float32)
                            _EMBEDDING_CACHE[emb_key] = cached
                        except Exception:
                            cached = None
            if cached is not None:
                results[idx] = cached
            else:
                missing_indices.append(idx)
                missing_keys.append(emb_key)

        if missing_indices:
            if use_hf:
                import torch

                for start in range(0, len(missing_indices), max(1, batch_size)):
                    chunk_idxs = missing_indices[start : start + batch_size]
                    chunk_keys = missing_keys[start : start + batch_size]
                    pil_batch = [load_image(images[i]) for i in chunk_idxs]
                    model_inputs = self._hf_processor(images=pil_batch, return_tensors="pt")
                    model_inputs = {
                        k: v.to(self._device) for k, v in model_inputs.items()
                    }
                    with torch.no_grad():
                        vision_outputs = self._hf_model.vision_model(**model_inputs)
                        image_embeddings = self._hf_model.visual_projection(
                            vision_outputs.pooler_output
                        )
                    vecs = image_embeddings.cpu().numpy().astype(np.float32)
                    norms = np.linalg.norm(vecs, axis=1, keepdims=True)
                    vecs = np.divide(vecs, norms, out=np.zeros_like(vecs), where=norms > 0.0)

                    for local_i, orig_idx in enumerate(chunk_idxs):
                        vec = vecs[local_i]
                        results[orig_idx] = vec
                        emb_key = chunk_keys[local_i]
                        if emb_key is not None:
                            _EMBEDDING_CACHE[emb_key] = vec
                            if self.cache_dir is not None:
                                try:
                                    self.cache_dir.mkdir(parents=True, exist_ok=True)
                                    np.save(self.cache_dir / f"{emb_key}.npy", vec)
                                except OSError:
                                    pass
            else:
                for orig_idx, emb_key in zip(missing_indices, missing_keys):
                    vec = self._offline_descriptor(load_image(images[orig_idx]))
                    norm = float(np.linalg.norm(vec))
                    if norm > 0.0:
                        vec = vec / norm
                    vec = vec.astype(np.float32)
                    results[orig_idx] = vec
                    if emb_key is not None:
                        _EMBEDDING_CACHE[emb_key] = vec
                        if self.cache_dir is not None:
                            try:
                                self.cache_dir.mkdir(parents=True, exist_ok=True)
                                np.save(self.cache_dir / f"{emb_key}.npy", vec)
                            except OSError:
                                pass

        return np.stack([r for r in results if r is not None]).astype(np.float32)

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

        feature_matrix = self.feature_extractor.extract_features_batch(
            [sample.image_path for sample in selected_samples]
        ).astype(np.float64)

        self.classifier = LogisticRegression(
            C=self.c_param,
            max_iter=1000,
            random_state=self.random_seed,
            solver="liblinear",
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

        with start_trace_span("clip_linear_probe", span_type="TOOL") as span:
            set_span_io(
                span,
                inputs={
                    "sample_id": sample.sample_id,
                    "model_name": self.model_name,
                    "train_split_ratio": self.train_split_ratio,
                },
            )
            feature_vector = self.feature_extractor.extract_features(sample.image_path)

            if self.is_trained and self.classifier is not None:
                feat_row = feature_vector.reshape(1, -1).astype(np.float64)
                if not np.all(np.isfinite(feat_row)):
                    raise ValueError("Non-finite values in CLIP feature vector.")
                # Apple Silicon Accelerate BLAS can set spurious FPU flags during float64 matmul
                with np.errstate(divide="ignore", over="ignore", invalid="ignore"):
                    glitch_probability = float(self.classifier.predict_proba(feat_row)[0, 1])
                if not np.isfinite(glitch_probability):
                    raise FloatingPointError("Non-finite probability returned by CLIP linear probe.")

                is_glitched = glitch_probability >= 0.5
                confidence = glitch_probability if is_glitched else 1.0 - glitch_probability
                explanation = f"Linear probe glitch probability: {glitch_probability:.3f}"

            else:
                is_glitched = False
                confidence = 0.5
                explanation = "Linear probe not trained; returning uninformative default."

            latency_ms = (time.perf_counter() - start_time) * 1000.0
            result = PredictionResult(
                sample_id=sample.sample_id,
                is_glitched=bool(is_glitched),
                confidence=float(confidence),
                # The probe can't tell glitch types apart, so glitched -> OTHER, clean -> CLEAN
                predicted_type=GlitchCategory.OTHER if is_glitched else GlitchCategory.CLEAN,
                explanation=explanation,
                latency_ms=latency_ms,
            )
            set_span_io(
                span,
                outputs={
                    "is_glitched": result.is_glitched,
                    "confidence": round(result.confidence, 4),
                    "predicted_type": result.predicted_type.value,
                    "latency_ms": round(result.latency_ms, 2),
                },
            )
            return result

    def predict_batch(self, samples: List[GlitchSample]) -> List[PredictionResult]:
        """Vectorized batch prediction using batched CLIP extraction and a single NumPy/sklearn call."""
        if not samples:
            return []

        start_time = time.perf_counter()
        feature_matrix = self.feature_extractor.extract_features_batch(
            [sample.image_path for sample in samples]
        ).astype(np.float64)

        if self.is_trained and self.classifier is not None:
            if not np.all(np.isfinite(feature_matrix)):
                raise ValueError("Non-finite values in CLIP feature matrix.")
            # Apple Silicon Accelerate BLAS can set spurious FPU flags during float64 dgemm
            with np.errstate(divide="ignore", over="ignore", invalid="ignore"):
                probs = self.classifier.predict_proba(feature_matrix)[:, 1]
            if not np.all(np.isfinite(probs)):
                raise FloatingPointError("Non-finite probabilities returned by CLIP linear probe.")
            is_glitched_arr = probs >= 0.5
            conf_arr = np.where(is_glitched_arr, probs, 1.0 - probs)
        else:
            probs = np.full(len(samples), 0.5, dtype=np.float64)
            is_glitched_arr = np.zeros(len(samples), dtype=bool)
            conf_arr = np.full(len(samples), 0.5, dtype=np.float64)

        per_sample_ms = ((time.perf_counter() - start_time) * 1000.0) / len(samples)
        trained = self.is_trained and self.classifier is not None
        return [
            PredictionResult(
                sample_id=sample.sample_id,
                is_glitched=bool(glitched),
                confidence=float(conf),
                predicted_type=GlitchCategory.OTHER if glitched else GlitchCategory.CLEAN,
                explanation=(
                    f"Linear probe glitch probability: {float(prob):.3f}"
                    if trained
                    else "Linear probe not trained; returning uninformative default."
                ),
                latency_ms=per_sample_ms,
            )
            for sample, prob, glitched, conf in zip(samples, probs, is_glitched_arr, conf_arr)
        ]
