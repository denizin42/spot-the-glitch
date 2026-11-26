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
