"""Tests for dataset loading, synthetic generation, and filtering."""

import tempfile
from pathlib import Path

import pytest

from spot_the_glitch.analysis.taxonomy import GlitchCategory
from spot_the_glitch.datasets.refglitch import RefGlitchDataset
from spot_the_glitch.datasets.registry import get_dataset
from spot_the_glitch.datasets.synthetic_fixtures import generate_sample_fixtures
from spot_the_glitch.datasets.videogameqa import VideoGameQABenchDataset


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


def test_stratified_split_validates_ratio():
    ds = get_dataset("sample")
    for bad_ratio in (0.0, -0.1, 1.0, 1.5):
        with pytest.raises(ValueError):
            ds.stratified_split(train_ratio=bad_ratio)


def test_stratified_split_preserves_classes_and_no_leakage():
    ds = get_dataset("sample")
    train_a, test_a = ds.stratified_split(train_ratio=0.4, random_seed=42)
    train_b, test_b = ds.stratified_split(train_ratio=0.4, random_seed=42)

    assert len(train_a) > 0 and len(test_a) > 0
    assert len(train_a) + len(test_a) == len(ds)

    train_ids = {s.sample_id for s in train_a}
    test_ids = {s.sample_id for s in test_a}
    assert train_ids.isdisjoint(test_ids)
    assert train_ids | test_ids == {s.sample_id for s in ds.samples}

    assert any(not s.is_glitched for s in train_a)
    assert any(s.is_glitched for s in train_a)
    assert any(not s.is_glitched for s in test_a)
    assert any(s.is_glitched for s in test_a)

    assert [s.sample_id for s in train_a] == [s.sample_id for s in train_b]
    assert [s.sample_id for s in test_a] == [s.sample_id for s in test_b]


def test_videogameqa_loader(tmp_path):
    import json

    ann_dir = tmp_path / "annotations"
    img_dir = tmp_path / "images"
    ann_dir.mkdir()
    img_dir.mkdir()
    (img_dir / "g1.png").write_bytes(b"fake")
    (img_dir / "g2.png").write_bytes(b"fake")

    records = [
        {"id": "vg_1", "image": "g1.png", "has_bug": True, "bug_type": "clipping", "game": "Halo"},
        {"id": "vg_2", "file_name": "g2.png", "is_glitched": False, "category": "ui"},
        {"id": "vg_skip", "has_bug": True},  # missing image -> skipped
    ]
    (ann_dir / "test.json").write_text(json.dumps(records), encoding="utf-8")

    ds = VideoGameQABenchDataset(tmp_path, split="test")
    assert len(ds) == 2
    assert ds.samples[0].sample_id == "vg_1"
    assert ds.samples[0].image_path == img_dir / "g1.png"
    assert ds.samples[0].is_glitched is True
    assert ds.samples[0].glitch_type == GlitchCategory.CLIPPING
    assert ds.samples[0].game_name == "Halo"
    assert ds.samples[1].is_glitched is False
    assert ds.samples[1].glitch_type == GlitchCategory.CLEAN


def test_refglitch_loader(tmp_path):
    import json

    frames_dir = tmp_path / "frames"
    frames_dir.mkdir()
    (frames_dir / "clean_1.png").write_bytes(b"ref")
    (frames_dir / "glitch_1.png").write_bytes(b"test")

    pairs = [
        {
            "id": "rg_1",
            "test_frame": "glitch_1.png",
            "reference_frame": "clean_1.png",
            "is_glitched": True,
            "glitch_category": "texture",
            "game": "Cyberpunk",
        },
        {
            "id": "rg_2",
            "image": "clean_1.png",
            "clean_frame": "clean_1.png",
            "is_glitched": False,
        },
        {"id": "rg_skip"},
    ]
    (tmp_path / "pairs.json").write_text(json.dumps(pairs), encoding="utf-8")

    ds = RefGlitchDataset(tmp_path, split="test")
    assert len(ds) == 2
    assert ds.samples[0].image_path == frames_dir / "glitch_1.png"
    assert ds.samples[0].reference_image_path == frames_dir / "clean_1.png"
    assert ds.samples[0].is_glitched is True
    assert ds.samples[0].glitch_type == GlitchCategory.TEXTURE
    assert ds.samples[1].is_glitched is False
    assert ds.samples[1].glitch_type == GlitchCategory.CLEAN
