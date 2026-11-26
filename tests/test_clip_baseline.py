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

    matmul_warnings = [w for w in caught if "matmul" in str(w.message)]
    assert matmul_warnings == []
