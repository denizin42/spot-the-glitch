"""Tests for dataset loading, synthetic generation, and filtering."""

from pathlib import Path
import tempfile
import pytest

from spot_the_glitch.analysis.taxonomy import GlitchCategory
from spot_the_glitch.datasets.base import GlitchSample
from spot_the_glitch.datasets.registry import get_dataset
from spot_the_glitch.datasets.synthetic_fixtures import generate_sample_fixtures


def test_synthetic_fixtures_generation():
    with tempfile.TemporaryDirectory() as tmpdir:
        tmp_path = Path(tmpdir)
        samples = generate_sample_fixtures(tmp_path)

        assert len(samples) >= 5
        assert (tmp_path / "metadata.json").exists()
        assert (tmp_path / "clean_reference.png").exists()

        # Check sample attributes
        for s in samples:
            assert s.image_path.exists()
            assert isinstance(s.is_glitched, bool)
            assert isinstance(s.glitch_type, GlitchCategory)
            # Test image loader
            img = s.load_image()
            assert img.size == (400, 300)


def test_sample_dataset_loading_and_filtering():
    ds = get_dataset("sample")
    assert len(ds) >= 5

    # Check distribution
    dist = ds.get_distribution()
    assert dist["total_clean"] >= 2
    assert dist["total_glitched"] >= 3

    # Check filtering
    clipping_samples = ds.filter_by_glitch_type(GlitchCategory.CLIPPING)
    assert len(clipping_samples) >= 1
    for s in clipping_samples:
        assert s.glitch_type == GlitchCategory.CLIPPING
        assert s.is_glitched is True
