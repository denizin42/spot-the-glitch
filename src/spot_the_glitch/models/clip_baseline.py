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
            from transformers import AutoModel, AutoProcessor
            from transformers.utils import logging as hf_logging

            dev = (
                "mps"
                if (self.device == "auto" and torch.backends.mps.is_available())
                else ("cuda" if torch.cuda.is_available() else "cpu")
            )
            prev_verbosity = hf_logging.get_verbosity()
            hf_logging.set_verbosity_error()
            hf_logging.disable_progress_bar()
            os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")
            try:
                try:
                    processor = AutoProcessor.from_pretrained(
                        self.model_name, local_files_only=True
                    )
                    model = AutoModel.from_pretrained(
                        self.model_name, local_files_only=True
                    ).to(dev)
                except Exception:
                    processor = AutoProcessor.from_pretrained(self.model_name)
                    model = AutoModel.from_pretrained(self.model_name).to(dev)
            finally:
                hf_logging.set_verbosity(prev_verbosity)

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

    def _encode_hf_inputs(self, model_inputs: Dict[str, Any]) -> np.ndarray:
        """Run vision forward pass for CLIP or SigLIP AutoModel backbones."""
        import torch

        assert self._hf_model is not None
        with torch.no_grad():
            vision_outputs = self._hf_model.vision_model(**model_inputs)
            pooled = vision_outputs.pooler_output
            if hasattr(self._hf_model, "visual_projection"):
                embeddings = self._hf_model.visual_projection(pooled)
            else:
                embeddings = pooled
        return embeddings.cpu().numpy().astype(np.float32)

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

    def _load_cached_embedding(self, emb_key: Optional[str]) -> Optional[np.ndarray]:
        """Return a cached float32 embedding from memory or disk if available."""
        if emb_key is None:
            return None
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
                    return None
        return None

    def _save_cached_embedding(self, emb_key: Optional[str], vec: np.ndarray) -> None:
        """Store an embedding in the process cache and persist it to disk if enabled."""
        if emb_key is None:
            return
        _EMBEDDING_CACHE[emb_key] = vec
        if self.cache_dir is not None:
            try:
                self.cache_dir.mkdir(parents=True, exist_ok=True)
                np.save(self.cache_dir / f"{emb_key}.npy", vec)
            except OSError:
                pass

    def extract_features(self, image: Union[Image.Image, Path, str]) -> np.ndarray:
        """Extract a 512-dim L2-normalized feature vector for an image.

        Uses the HuggingFace CLIP vision encoder + projection when available,
        otherwise a deterministic offline descriptor so tests run without weights.
        Results for file-backed images are cached in memory and on disk (`data/cache/clip_embeddings`).
        """
        use_hf = self._try_init_hf_clip()
        backend = "hf" if use_hf else "offline"
        emb_key = self._embedding_cache_key(image, backend)

        cached = self._load_cached_embedding(emb_key)
        if cached is not None:
            return cached

        img = load_image(image)

        if use_hf and self._hf_processor is not None:
            model_inputs = self._hf_processor(images=img, return_tensors="pt")
            model_inputs = {
                input_name: input_tensor.to(self._device)
                for input_name, input_tensor in model_inputs.items()
            }
            feature_vector = self._encode_hf_inputs(model_inputs)[0]
        else:
            # No CLIP/SigLIP available
            feature_vector = self._offline_descriptor(img)

        vector_length = float(np.linalg.norm(feature_vector))

        if vector_length > 0.0:
            feature_vector = feature_vector / vector_length

        result = feature_vector.astype(np.float32)
        self._save_cached_embedding(emb_key, result)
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
            cached = self._load_cached_embedding(emb_key)
            if cached is not None:
                results[idx] = cached
            else:
                missing_indices.append(idx)
                missing_keys.append(emb_key)

        if missing_indices:
            if use_hf and self._hf_processor is not None:
                for start in range(0, len(missing_indices), max(1, batch_size)):
                    chunk_idxs = missing_indices[start : start + batch_size]
                    chunk_keys = missing_keys[start : start + batch_size]
                    pil_batch = [load_image(images[i]) for i in chunk_idxs]
                    model_inputs = self._hf_processor(images=pil_batch, return_tensors="pt")
                    model_inputs = {
                        k: v.to(self._device) for k, v in model_inputs.items()
                    }
                    vecs = self._encode_hf_inputs(model_inputs)
                    norms = np.linalg.norm(vecs, axis=1, keepdims=True)
                    vecs = np.divide(vecs, norms, out=np.zeros_like(vecs), where=norms > 0.0)

                    for local_i, orig_idx in enumerate(chunk_idxs):
                        vec = vecs[local_i]
                        results[orig_idx] = vec
                        self._save_cached_embedding(chunk_keys[local_i], vec)
            else:
                for orig_idx, emb_key in zip(missing_indices, missing_keys):
                    vec = self._offline_descriptor(load_image(images[orig_idx]))
                    norm = float(np.linalg.norm(vec))
                    if norm > 0.0:
                        vec = vec / norm
                    vec = vec.astype(np.float32)
                    results[orig_idx] = vec
                    self._save_cached_embedding(emb_key, vec)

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
        decision_threshold: float = 0.5,
        backbone_names: Optional[List[str]] = None,
    ):
        names = list(backbone_names) if backbone_names else [model_name]
        display_backbone = "+".join(names)
        super().__init__(model_name=f"clip-linear-probe({display_backbone})")
        self.backbone_names = names
        self.feature_extractors = [CLIPFeatureExtractor(model_name=name) for name in names]
        self.feature_extractor = self.feature_extractors[0]
        self.c_param = c_param
        self.random_seed = random_seed
        self.decision_threshold = float(decision_threshold)
        self.classifier: Optional[LogisticRegression] = None
        self.is_trained = False
        self.train_split_ratio: float = 0.0

    def _extract_single_vector(self, image: Union[Image.Image, Path, str]) -> np.ndarray:
        """Extract and concatenate L2-normalized embeddings across all configured backbones."""
        if len(self.feature_extractors) == 1:
            return self.feature_extractor.extract_features(image)
        parts = [ext.extract_features(image) for ext in self.feature_extractors]
        return np.concatenate(parts, axis=0).astype(np.float32)

    def _extract_feature_matrix(self, samples: List[GlitchSample]) -> np.ndarray:
        """Extract and horizontally concatenate batch embeddings across all configured backbones."""
        paths: List[Union[Image.Image, Path, str]] = [sample.image_path for sample in samples]
        if len(self.feature_extractors) == 1:
            return self.feature_extractor.extract_features_batch(paths).astype(np.float64)
        mats = [ext.extract_features_batch(paths).astype(np.float64) for ext in self.feature_extractors]
        return np.hstack(mats)

    def _select_training_subset(
        self, train_samples: List[GlitchSample], train_split: float
    ) -> Tuple[List[GlitchSample], np.ndarray]:
        """Select a stratified training subset and binary label array (1=glitched, 0=clean)."""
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

        labels = np.array([int(sample.is_glitched) for sample in selected_samples])
        if len(set(labels.tolist())) < 2:
            raise ValueError("Linear probe needs at least one glitched and one clean training sample.")
        return selected_samples, labels

    def _fit_classifier(self, feature_matrix: np.ndarray, labels: np.ndarray) -> None:
        """Fit the L2-regularized LogisticRegression classifier with Apple Silicon BLAS guard."""
        self.classifier = LogisticRegression(
            C=self.c_param,
            max_iter=1000,
            random_state=self.random_seed,
            solver="liblinear",
        )
        with np.errstate(divide="ignore", over="ignore", invalid="ignore"):
            self.classifier.fit(feature_matrix, labels)
        self.is_trained = True

    def fit(self, train_samples: List[GlitchSample], train_split: float = 1.0) -> Dict[str, Any]:
        """Fit a LogisticRegression linear probe on a stratified fraction of the training samples.

        Takes at least one glitched and one clean sample so the probe always sees both classes.
        Returns training sample count, split ratio, and training time.
        """
        start_time = time.perf_counter()
        self.train_split_ratio = train_split
        selected_samples, labels = self._select_training_subset(train_samples, train_split)

        feature_matrix = self._extract_feature_matrix(selected_samples)
        self._fit_classifier(feature_matrix, labels)
        end_time = time.perf_counter()

        return {
            "training_samples": len(selected_samples),
            "split_ratio": train_split,
            "training_time_sec": round(end_time - start_time, 4),
        }

    def fit_calibrated(
        self,
        train_samples: List[GlitchSample],
        train_split: float = 1.0,
        c_grid: Tuple[float, ...] = (0.25, 0.5, 1.0, 2.0, 5.0, 10.0, 20.0),
        target_fpr: Optional[float] = 0.05,
        cv_folds: int = 5,
    ) -> Dict[str, Any]:
        """Tune regularization C and decision_threshold strictly via StratifiedKFold CV.

        Selects the (C, threshold) pair maximizing out-of-fold F1 subject to
        out-of-fold FPR <= target_fpr (when target_fpr is not None), with zero test leakage.
        """
        from sklearn.model_selection import StratifiedKFold, cross_val_predict

        from spot_the_glitch.evaluation.metrics import calculate_metrics

        start_time = time.perf_counter()
        self.train_split_ratio = train_split
        selected_samples, labels = self._select_training_subset(train_samples, train_split)

        feature_matrix = self._extract_feature_matrix(selected_samples)

        min_class_count = int(min(np.sum(labels == 0), np.sum(labels == 1)))
        n_splits = max(2, min(cv_folds, min_class_count))
        cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=self.random_seed)
        y_true_list = [bool(v) for v in labels.tolist()]
        thresholds = (
            [round(x, 2) for x in np.linspace(0.30, 0.90, 61)]
            if target_fpr is None
            else [round(x, 2) for x in np.linspace(0.50, 0.98, 49)]
        )

        best_feasible: Optional[Tuple[float, float, float, float]] = None
        best_fallback: Optional[Tuple[float, float, float, float]] = None

        with np.errstate(divide="ignore", over="ignore", invalid="ignore"):
            for c_val in c_grid:
                clf = LogisticRegression(
                    C=float(c_val),
                    max_iter=1000,
                    random_state=self.random_seed,
                    solver="liblinear",
                )
                oof_probs = cross_val_predict(
                    clf, feature_matrix, labels, cv=cv, method="predict_proba"
                )[:, 1]
                for thr in thresholds:
                    m = calculate_metrics(y_true_list, [bool(p >= thr) for p in oof_probs])
                    fpr_val = float(m["false_positive_rate"])
                    f1_val = float(m["f1"])
                    if best_fallback is None or (fpr_val < best_fallback[2]) or (
                        fpr_val == best_fallback[2] and f1_val > best_fallback[3]
                    ):
                        best_fallback = (float(c_val), float(thr), fpr_val, f1_val)
                    if target_fpr is None or fpr_val < target_fpr:
                        if best_feasible is None or f1_val > best_feasible[3]:
                            best_feasible = (float(c_val), float(thr), fpr_val, f1_val)

        chosen_c, chosen_thr, chosen_fpr, chosen_f1 = best_feasible or best_fallback  # type: ignore[misc]
        self.c_param = chosen_c
        self.decision_threshold = chosen_thr
        self._fit_classifier(feature_matrix, labels)
        end_time = time.perf_counter()

        return {
            "training_samples": len(selected_samples),
            "split_ratio": train_split,
            "training_time_sec": round(end_time - start_time, 4),
            "selected_c": chosen_c,
            "decision_threshold": chosen_thr,
            "cv_fpr": round(chosen_fpr, 4),
            "cv_f1": round(chosen_f1, 4),
            "target_fpr": target_fpr,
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
            feature_vector = self._extract_single_vector(sample.image_path)

            if self.is_trained and self.classifier is not None:
                feat_row = feature_vector.reshape(1, -1).astype(np.float64)
                if not np.all(np.isfinite(feat_row)):
                    raise ValueError("Non-finite values in CLIP feature vector.")
                # Apple Silicon Accelerate BLAS can set spurious FPU flags during float64 matmul
                with np.errstate(divide="ignore", over="ignore", invalid="ignore"):
                    glitch_probability = float(self.classifier.predict_proba(feat_row)[0, 1])
                if not np.isfinite(glitch_probability):
                    raise FloatingPointError("Non-finite probability returned by CLIP linear probe.")

                is_glitched = glitch_probability >= self.decision_threshold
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
        feature_matrix = self._extract_feature_matrix(samples)

        if self.is_trained and self.classifier is not None:
            if not np.all(np.isfinite(feature_matrix)):
                raise ValueError("Non-finite values in CLIP feature matrix.")
            # Apple Silicon Accelerate BLAS can set spurious FPU flags during float64 dgemm
            with np.errstate(divide="ignore", over="ignore", invalid="ignore"):
                probs = self.classifier.predict_proba(feature_matrix)[:, 1]
            if not np.all(np.isfinite(probs)):
                raise FloatingPointError("Non-finite probabilities returned by CLIP linear probe.")
            is_glitched_arr = probs >= self.decision_threshold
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
