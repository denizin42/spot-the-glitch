"""Tests for CLIP feature extraction and linear probe baseline."""

import numpy as np

from spot_the_glitch.datasets.registry import get_dataset
from spot_the_glitch.models.clip_baseline import CLIPFeatureExtractor, CLIPLinearProbeDetector


def test_clip_feature_extractor():
    ds = get_dataset("sample")
    sample = ds.samples[0]

    extractor = CLIPFeatureExtractor()
    feat = extractor.extract_features(sample.image_path)

    assert isinstance(feat, np.ndarray)
    assert len(feat) == 512
    # Check L2 normalization
    norm = np.linalg.norm(feat)
    assert abs(norm - 1.0) < 0.01


def test_clip_linear_probe_training_and_inference():
    ds = get_dataset("sample")
    samples = ds.samples

    detector = CLIPLinearProbeDetector(c_param=1.0)
    # Train on 20% small split as outlined in proposal
    info = detector.fit(samples, train_split=0.20)

    assert detector.is_trained is True
    assert info["training_samples"] >= 2
    assert "training_time_sec" in info

    # Predict on a sample
    pred = detector.predict(samples[0])
    assert isinstance(pred.is_glitched, bool)
    assert 0.0 <= pred.confidence <= 1.0
    assert pred.latency_ms > 0


def test_clip_linear_probe_no_matmul_warnings():
    import warnings

    ds = get_dataset("sample")
    detector = CLIPLinearProbeDetector(c_param=1.0)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", RuntimeWarning)
        detector.fit(ds.samples, train_split=0.50)
        detector.predict(ds.samples[0])
        detector.predict_batch(ds.samples * 15)

    matmul_warnings = [w for w in caught if "matmul" in str(w.message)]
    assert matmul_warnings == []


def test_clip_feature_extractor_caches_weights_and_embeddings(tmp_path):
    from spot_the_glitch.models import clip_baseline

    clip_baseline._EMBEDDING_CACHE.clear()
    ds = get_dataset("sample")
    sample = ds.samples[0]

    ext1 = CLIPFeatureExtractor(cache_dir=tmp_path)
    ext2 = CLIPFeatureExtractor(cache_dir=tmp_path)

    feat1 = ext1.extract_features(sample.image_path)
    feat2 = ext2.extract_features(sample.image_path)

    assert np.allclose(feat1, feat2)
    if ext1._hf_model is not None:
        assert ext1._hf_model is ext2._hf_model

    # Verify disk cache hit survives clearing in-memory cache
    cached_files = list(tmp_path.glob("*.npy"))
    assert len(cached_files) == 1
    clip_baseline._EMBEDDING_CACHE.clear()
    feat3 = ext2.extract_features(sample.image_path)
    assert np.allclose(feat1, feat3)


def test_clip_extract_features_batch_and_predict_batch_match_single(tmp_path):
    from spot_the_glitch.models import clip_baseline

    clip_baseline._EMBEDDING_CACHE.clear()
    ds = get_dataset("sample")
    samples = ds.samples

    ext = CLIPFeatureExtractor(cache_dir=tmp_path)
    batch_mat = ext.extract_features_batch([s.image_path for s in samples], batch_size=3)
    assert batch_mat.shape == (len(samples), 512)
    norms = np.linalg.norm(batch_mat, axis=1)
    assert np.allclose(norms, 1.0, atol=1e-3)

    single_mat = np.stack([ext.extract_features(s.image_path) for s in samples])
    assert np.allclose(batch_mat, single_mat, atol=1e-4)

    detector = CLIPLinearProbeDetector(c_param=1.0, random_seed=42)
    detector.feature_extractor = ext
    detector.fit(samples, train_split=0.50)

    single_preds = [detector.predict(s) for s in samples]
    batch_preds = detector.predict_batch(samples)
    assert len(batch_preds) == len(single_preds)
    for sp, bp in zip(single_preds, batch_preds):
        assert bp.sample_id == sp.sample_id
        assert bp.is_glitched == sp.is_glitched
        assert bp.predicted_type == sp.predicted_type
        assert abs(bp.confidence - sp.confidence) < 1e-4


def test_clip_feature_extractor_supports_siglip_without_visual_projection(tmp_path):
    """Verify AutoModel encoders without visual_projection (e.g., SigLIP 768-dim) work seamlessly."""
    from types import SimpleNamespace

    import torch

    from spot_the_glitch.models import clip_baseline

    clip_baseline._EMBEDDING_CACHE.clear()
    ds = get_dataset("sample")
    samples = ds.samples[:3]

    class StubSigLIPProcessor:
        def __call__(self, images, return_tensors="pt"):
            batch = images if isinstance(images, list) else [images]
            return {"pixel_values": torch.ones((len(batch), 3, 224, 224), dtype=torch.float32)}

    class StubSigLIPVision:
        def __call__(self, pixel_values):
            bsz = pixel_values.shape[0]
            base = torch.arange(1, 769, dtype=torch.float32).unsqueeze(0).repeat(bsz, 1)
            return SimpleNamespace(pooler_output=base)

    ext = CLIPFeatureExtractor(model_name="google/siglip-base-patch16-224", cache_dir=tmp_path)
    ext._hf_processor = StubSigLIPProcessor()
    ext._hf_model = SimpleNamespace(vision_model=StubSigLIPVision())
    ext._device = "cpu"
    ext._initialized = True

    vec = ext.extract_features(samples[0].image_path)
    assert vec.shape == (768,)
    assert abs(float(np.linalg.norm(vec)) - 1.0) < 1e-3

    mat = ext.extract_features_batch([s.image_path for s in samples], batch_size=2)
    assert mat.shape == (3, 768)
    assert np.allclose(mat[0], vec, atol=1e-5)


def test_clip_linear_probe_custom_decision_threshold():
    """Verify decision_threshold controls positive predictions in predict() and predict_batch()."""
    ds = get_dataset("sample")
    detector = CLIPLinearProbeDetector(c_param=1.0, decision_threshold=0.9999)
    detector.fit(ds.samples, train_split=1.0)

    single_preds = [detector.predict(s) for s in ds.samples]
    batch_preds = detector.predict_batch(ds.samples)
    assert all(not p.is_glitched for p in single_preds)
    assert all(not p.is_glitched for p in batch_preds)


def test_clip_linear_probe_fit_calibrated_selects_c_and_threshold():
    """Verify fit_calibrated() tunes C and decision_threshold strictly via CV on training data."""
    ds = get_dataset("sample")
    detector = CLIPLinearProbeDetector(random_seed=42)
    info = detector.fit_calibrated(
        ds.samples,
        train_split=1.0,
        c_grid=(0.5, 2.0, 10.0),
        target_fpr=0.05,
        cv_folds=3,
    )

    assert detector.is_trained is True
    assert info["selected_c"] in (0.5, 2.0, 10.0)
    assert 0.5 <= info["decision_threshold"] <= 0.99
    assert detector.c_param == info["selected_c"]
    assert detector.decision_threshold == info["decision_threshold"]
    assert "cv_fpr" in info and "cv_f1" in info

    info_unconstrained = detector.fit_calibrated(
        ds.samples, train_split=1.0, c_grid=(1.0, 5.0), target_fpr=None, cv_folds=3
    )
    assert 0.30 <= info_unconstrained["decision_threshold"] <= 0.90


def test_clip_linear_probe_multi_backbone_fusion(tmp_path):
    """Verify multi-backbone fusion concatenates embeddings and aligns predict/predict_batch."""
    from spot_the_glitch.models import clip_baseline

    clip_baseline._EMBEDDING_CACHE.clear()
    ds = get_dataset("sample")
    samples = ds.samples

    ext_a = CLIPFeatureExtractor(model_name="offline-a", cache_dir=tmp_path / "a")
    ext_a._initialized = True
    ext_b = CLIPFeatureExtractor(model_name="offline-b", cache_dir=tmp_path / "b")
    ext_b._initialized = True

    detector = CLIPLinearProbeDetector(
        backbone_names=["offline-a", "offline-b"],
        random_seed=42,
    )
    detector.feature_extractors = [ext_a, ext_b]
    detector.feature_extractor = ext_a

    mat = detector._extract_feature_matrix(samples)
    assert mat.shape == (len(samples), 1024)

    info = detector.fit_calibrated(samples, train_split=1.0, c_grid=(1.0, 5.0), target_fpr=0.05, cv_folds=3)
    assert detector.is_trained is True
    assert info["selected_c"] in (1.0, 5.0)

    single = [detector.predict(s) for s in samples]
    batch = detector.predict_batch(samples)
    for sp, bp in zip(single, batch):
        assert bp.is_glitched == sp.is_glitched
        assert abs(bp.confidence - sp.confidence) < 1e-4
