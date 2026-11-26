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


def test_refglitch_loader_string_labels(tmp_path):
    import json

    frames_dir = tmp_path / "frames"
    frames_dir.mkdir()
    (frames_dir / "f1.png").write_bytes(b"img")
    (frames_dir / "f2.png").write_bytes(b"img")
    (frames_dir / "f3.png").write_bytes(b"img")

    pairs = [
        {"id": "rg_false", "test_frame": "f1.png", "label": "false"},
        {"id": "rg_zero", "test_frame": "f2.png", "label": "0"},
        {"id": "rg_clean", "test_frame": "f3.png", "label": "clean"},
    ]
    (tmp_path / "pairs.json").write_text(json.dumps(pairs), encoding="utf-8")

    ds = RefGlitchDataset(tmp_path, split="test")
    assert len(ds) == 3
    for s in ds.samples:
        assert s.is_glitched is False
        assert s.glitch_type == GlitchCategory.CLEAN


def test_stratified_subsample_preserves_classes_and_caps_size():
    from spot_the_glitch.datasets.base import stratified_subsample

    ds = get_dataset("sample")
    sub = stratified_subsample(ds.samples, limit=4, random_seed=42)
    assert len(sub) == 4
    assert any(s.is_glitched for s in sub)
    assert any(not s.is_glitched for s in sub)
    assert [s.sample_id for s in sub] == [
        s.sample_id for s in stratified_subsample(ds.samples, limit=4, random_seed=42)
    ]
    assert len(stratified_subsample(ds.samples, limit=100)) == len(ds)


def test_balanced_category_subsample_and_glitchbench_label_export(tmp_path):
    import pandas as pd

    from spot_the_glitch.datasets.base import balanced_category_subsample
    from spot_the_glitch.datasets.glitchbench import (
        GlitchBenchDataset,
        export_glitchbench_category_labels,
    )

    raw_dir = tmp_path / "raw_gb" / "data"
    raw_dir.mkdir(parents=True)
    pd.DataFrame(
        {
            "id": ["s1", "s2", "s3", "s4"],
            "glitch-type": [
                "Physics, Collision, and Spawn Issues",
                "Animation and Pose Errors",
                "Rendering and Texture Issues",
                "Camera, User Interface and Lighting Issues",
            ],
            "game": ["GameA", "GameB", "GameC", "GameD"],
        }
    ).to_parquet(raw_dir / "test.parquet", index=False)

    filt_dir = tmp_path / "filt_gb"
    (filt_dir / "images").mkdir(parents=True)
    for sid in ("s1", "s2", "s3", "s4"):
        (filt_dir / "images" / f"{sid}.png").write_bytes(b"fake")

    labels_path = export_glitchbench_category_labels(tmp_path / "raw_gb", filt_dir)
    assert labels_path.exists()

    gb_ds = GlitchBenchDataset(filt_dir)
    assert len(gb_ds) == 4
    cats = {s.glitch_type for s in gb_ds.samples}
    assert cats == set(GlitchCategory.benchmark_glitch_types())
    assert all(not s.metadata["labels_withheld"] for s in gb_ds.samples)

    balanced = balanced_category_subsample(gb_ds.samples, per_category=1, random_seed=42)
    assert len(balanced) == 4
    assert {s.glitch_type for s in balanced} == set(GlitchCategory.benchmark_glitch_types())


def test_videogameqa_parquet_loader(tmp_path):
    import pandas as pd

    data_dir = tmp_path / "data"
    data_dir.mkdir()
    for cid in ("g1", "c1"):
        img_subdir = tmp_path / "images" / cid
        img_subdir.mkdir(parents=True)
        (img_subdir / "question_images_0.jpg").write_bytes(b"img")

    df = pd.DataFrame(
        [
            {
                "custom_id": "g1",
                "question_categories": ["GlitchDetection", "BugDetection"],
                "question": "Is there a glitch?",
                "ground_truth": '{"glitch_detected": true}',
                "media_path": ["question_images_0.jpg"],
                "media_type": "images",
                "media_folder": "./image/g1/",
                "media_source": "12345",
            },
            {
                "custom_id": "c1",
                "question_categories": ["ClippingDetection", "ParametricTest"],
                "question": "Is clipping visible?",
                "ground_truth": '{"clipping_detected": false}',
                "media_path": ["question_images_0.jpg"],
                "media_type": "images",
                "media_folder": "./image/c1/",
                "media_source": "67890",
            },
            {
                "custom_id": "v1",
                "question_categories": ["GlitchDetection"],
                "question": "Video glitch?",
                "ground_truth": '{"glitch_detected": true}',
                "media_path": ["video.mp4"],
                "media_type": "videos",
                "media_folder": "./videos/v1/",
                "media_source": "999",
            },
            {
                "custom_id": "u1",
                "question_categories": ["Unit test"],
                "question": "Count taxis",
                "ground_truth": '{"taxi_count": 2}',
                "media_path": ["question_images_0.jpg"],
                "media_type": "images",
                "media_folder": "./image/u1/",
                "media_source": "111",
            },
        ]
    )
    df.to_parquet(data_dir / "test-00000-of-00001.parquet", index=False)

    ds = VideoGameQABenchDataset(tmp_path, split="test")
    assert len(ds) == 2
    assert ds.samples[0].sample_id == "g1"
    assert ds.samples[0].image_path == tmp_path / "images" / "g1" / "question_images_0.jpg"
    assert ds.samples[0].is_glitched is True
    assert ds.samples[0].game_name == "12345"
    assert ds.samples[1].sample_id == "c1"
    assert ds.samples[1].is_glitched is False
    assert ds.samples[1].glitch_type == GlitchCategory.CLEAN


def test_refglitch_jsonl_loader(tmp_path):
    import json

    ref1 = tmp_path / "keyframes_godot_clipping" / "godot_clipping_029" / "frame_000.jpg"
    test1 = tmp_path / "keyframes_godot_clipping" / "godot_clipping_029" / "frame_012.jpg"
    ref1.parent.mkdir(parents=True)
    ref1.write_bytes(b"ref")
    test1.write_bytes(b"test")

    rows = [
        {
            "ref_path": "keyframes_godot_clipping/godot_clipping_029/frame_000.jpg",
            "test_path": "keyframes_godot_clipping/godot_clipping_029/frame_012.jpg",
            "label": 1,
            "class": "clipping",
        },
        {
            "ref_path": "keyframes_godot_texture/godot_texture_001/frame_000.jpg",
            "test_path": "keyframes_godot_texture/godot_texture_001/frame_005.jpg",
            "label": 0,
            "class": "normal",
        },
        {
            "ref_path": "keyframes_godot_floating/godot_floating_002/frame_000.jpg",
            "test_path": "keyframes_godot_floating/godot_floating_002/frame_008.jpg",
            "label": 1,
            "class": "floating",
        },
    ]
    jsonl_content = "\n".join(json.dumps(r) for r in rows) + "\n\n"
    (tmp_path / "godot_all_1000samples.jsonl").write_text(jsonl_content, encoding="utf-8")

    ds = RefGlitchDataset(tmp_path, split="test")
    assert len(ds) == 3
    assert ds.samples[0].image_path == test1
    assert ds.samples[0].reference_image_path == ref1
    assert ds.samples[0].is_glitched is True
    assert ds.samples[0].glitch_type == GlitchCategory.CLIPPING
    assert ds.samples[1].is_glitched is False
    assert ds.samples[1].glitch_type == GlitchCategory.CLEAN
    assert ds.samples[2].is_glitched is True
    assert ds.samples[2].glitch_type == GlitchCategory.CLIPPING


def test_sample_dataset_resolves_prefixed_relative_metadata_paths(tmp_path):
    """Ensure SampleGlitchDataset never doubles root_dir when metadata stores prefixed relative paths."""
    import json

    from spot_the_glitch.datasets.synthetic_fixtures import (
        SampleGlitchDataset,
        generate_sample_fixtures,
    )

    sample_dir = tmp_path / "data" / "sample_data"
    generate_sample_fixtures(sample_dir)

    # Simulate a legacy metadata.json containing prefixed relative paths (data/sample_data/clean_01.png)
    meta_path = sample_dir / "metadata.json"
    records = json.loads(meta_path.read_text(encoding="utf-8"))
    for rec in records:
        rec["image_path"] = f"data/sample_data/{Path(rec['image_path']).name}"
        if rec.get("reference_image_path"):
            rec["reference_image_path"] = (
                f"data/sample_data/{Path(rec['reference_image_path']).name}"
            )
    meta_path.write_text(json.dumps(records, indent=2), encoding="utf-8")

    ds = SampleGlitchDataset(root_dir=sample_dir)
    assert len(ds) >= 7
    for s in ds.samples:
        assert s.image_path.exists(), f"Missing resolved image: {s.image_path}"
        if s.reference_image_path is not None:
            assert s.reference_image_path.exists(), f"Missing ref image: {s.reference_image_path}"
