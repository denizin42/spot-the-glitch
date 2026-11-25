"""Tests for the static-image dataset filter (scripts/filter_datasets.py)."""

import importlib.util
import io
import json
from pathlib import Path

import pandas as pd
import pytest
from PIL import Image

from spot_the_glitch.datasets.filtering import FilterError, filter_dataset, is_static_image
from spot_the_glitch.datasets.glitchbench import GlitchBenchDataset
from spot_the_glitch.datasets.refglitch import RefGlitchDataset
from spot_the_glitch.datasets.videogameqa import VideoGameQABenchDataset


def image_bytes(fmt="PNG", color=(10, 20, 30)):
    buf = io.BytesIO()
    Image.new("RGB", (8, 8), color).save(buf, format=fmt)
    return buf.getvalue()


def animated_bytes(fmt):
    frames = [Image.new("RGB", (8, 8), c) for c in ((255, 0, 0), (0, 255, 0))]
    buf = io.BytesIO()
    frames[0].save(buf, format=fmt, save_all=True, append_images=frames[1:])
    return buf.getvalue()


def put(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data)


def snapshot(root):
    return {p.relative_to(root): p.read_bytes() for p in root.rglob("*") if p.is_file()}


def vgqa_row(cid, gt, categories=("GlitchDetection",), media=("q.jpg",), kind="images"):
    return {
        "custom_id": cid,
        "question_categories": list(categories),
        "question": "Q?",
        "ground_truth": gt if isinstance(gt, str) else json.dumps(gt),
        "media_path": list(media),
        "media_type": kind,
        "media_folder": f"./image/{cid}/",
        "media_source": "1",
    }


def make_vgqa(root, rows):
    (root / "data").mkdir(parents=True)
    pd.DataFrame(rows).to_parquet(root / "data" / "test-00000-of-00001.parquet", index=False)


@pytest.fixture
def vgqa(tmp_path):
    root = tmp_path / "raw" / "videogameqa"
    make_vgqa(
        root,
        [
            vgqa_row("g1", {"glitch_detected": True}),
            vgqa_row("unit", {"taxi_count": 2}, ["Unit test"]),
            vgqa_row("c1", {"clipping_detected": False}, ["ClippingDetection"]),
            vgqa_row("c2", {"clipping_detected": True}, ["ClippingDetection"]),
            vgqa_row("v1", {"glitch_detected": True}, media=["v.mp4"], kind="videos"),
            vgqa_row("pair", {"glitch_detected": True}, media=["a.jpg", "b.jpg"]),
            vgqa_row("gif", {"glitch_detected": True}, media=["a.gif"]),
            vgqa_row("report", "free text"),
            vgqa_row("missing", {"glitch_detected": False}),
            vgqa_row("broken", {"glitch_detected": False}),
            vgqa_row("badlabel", {"glitch_detected": "false"}),
            vgqa_row("esc", {"glitch_detected": True}, media=["../../../../secret.jpg"]),
            vgqa_row("g1", {"glitch_detected": False}),
        ],
    )
    for cid in ("g1", "c1", "c2", "unit", "badlabel", "esc"):
        put(root / "images" / cid / "q.jpg", image_bytes("JPEG"))
    put(root / "images" / "broken" / "q.jpg", image_bytes("JPEG")[:60])
    put(root / "videos" / "v1" / "v.mp4", b"x" * 5000)
    put(root / ".cache" / "huggingface" / "lock", b"x" * 9000)
    put(tmp_path / "secret.jpg", image_bytes("JPEG"))
    return root


def test_vgqa_keeps_only_labelled_single_images(vgqa, tmp_path):
    before = snapshot(vgqa)
    out = tmp_path / "out"
    rep = filter_dataset("videogameqa", vgqa, out, apply=True)

    assert rep.records_total == 13
    assert rep.records_kept == 3
    assert rep.records_removed == 10 == sum(rep.removed_reasons.values())
    assert rep.removed_reasons["non-image media (videos)"] == 1
    assert rep.removed_reasons["multiple images"] == 1
    assert rep.removed_reasons["missing image"] == 1
    assert rep.removed_reasons["duplicate sample id"] == 1
    assert rep.removed_reasons["image path outside dataset"] == 1
    assert {p["id"] for p in rep.problems} == {"missing", "broken", "badlabel", "esc", "g1"}
    assert snapshot(vgqa) == before
    assert len(list((out / "videogameqa").rglob("*.jpg"))) == 3
    assert not list(out.rglob("*.mp4"))
    assert rep.files_before == len(before) - 1  # HF download cache is not dataset content
    assert rep.bytes_before > rep.bytes_after > 0
    assert rep.bytes_after == sum(
        p.stat().st_size for p in (out / "videogameqa").rglob("*") if p.is_file()
    )
    assert rep.files_kept + rep.files_removed == rep.files_before
    assert rep.files_kept == 3


def test_vgqa_output_matches_raw_loader(vgqa, tmp_path):
    filter_dataset("videogameqa", vgqa, tmp_path / "out", apply=True)
    filtered = VideoGameQABenchDataset(tmp_path / "out" / "videogameqa")
    raw = {s.sample_id: s for s in VideoGameQABenchDataset(vgqa) if s.sample_id != "g1"}
    # Order matters: it determines seeded train/test splits.
    assert [s.sample_id for s in filtered] == ["g1", "c1", "c2"]
    for s in filtered:
        assert s.load_image().size == (8, 8)
        if s.sample_id in raw:
            r = raw[s.sample_id]
            assert (s.is_glitched, s.glitch_type) == (r.is_glitched, r.glitch_type)
            assert s.image_path.read_bytes() == r.image_path.read_bytes()


def make_glitchbench(root):
    (root / "data").mkdir(parents=True)
    ids = ["slice_0_a-1", "slice_0_b-2", "bad", "anim"]
    blobs = [image_bytes("PNG"), image_bytes("JPEG"), b"not an image", animated_bytes("GIF")]
    pd.DataFrame(
        {
            "image": [{"bytes": b, "path": None} for b in blobs],
            "id": ids,
            "glitch-type": ["SECRETTYPE"] * 4,
            "game": ["SECRETGAME"] * 4,
            "description": ["secret"] * 4,
        }
    ).to_parquet(root / "data" / "validation-00000-of-00001.parquet", index=False)


def test_glitchbench_extracts_images_and_ids_only(tmp_path):
    root = tmp_path / "raw" / "glitchbench"
    make_glitchbench(root)
    out = tmp_path / "out"
    rep = filter_dataset("glitchbench", root, out, apply=True)

    assert (rep.records_total, rep.records_kept) == (4, 2)
    ids = json.loads((out / "glitchbench" / "ids.json").read_text())
    assert ids == [
        {"id": "slice_0_a-1", "image": "images/slice_0_a-1.png"},
        {"id": "slice_0_b-2", "image": "images/slice_0_b-2.jpg"},
    ]
    assert (out / "glitchbench" / ids[0]["image"]).read_bytes() == image_bytes("PNG")
    for blob in snapshot(out).values():
        assert b"SECRET" not in blob
    loaded = GlitchBenchDataset(out / "glitchbench")
    assert [s.sample_id for s in loaded] == ["slice_0_a-1", "slice_0_b-2"]
    assert all(s.metadata["labels_withheld"] for s in loaded)


def make_refglitch(root):
    rows = [
        {"ref_path": "kf/a/0.jpg", "test_path": "kf/a/1.jpg", "label": 1, "class": "missing_obj"},
        {"ref_path": "kf/a/0.jpg", "test_path": "kf/gone.jpg", "label": 1, "class": "texture"},
        {"ref_path": "kf/a/0.jpg", "test_path": "kf/a/2.jpg", "label": 0, "class": "normal"},
        {"ref_path": "kf/noref.jpg", "test_path": "kf/a/3.jpg", "label": 1, "class": "floating"},
        {"ref_path": "kf/a/0.jpg", "test_path": "kf/a/4.jpg", "class": "floating"},
    ]
    for i in range(7):
        put(root / "kf" / "a" / f"{i}.jpg", image_bytes("JPEG", (i * 20, 0, 0)))
    put(root / "video_godot" / "x.mp4", b"v" * 4000)
    (root / "godot_all_1000samples.jsonl").write_text(
        "\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8"
    )


def test_refglitch_keeps_test_and_reference_frames(tmp_path):
    root = tmp_path / "raw" / "refglitch"
    make_refglitch(root)
    out = tmp_path / "out"
    rep = filter_dataset("refglitch", root, out, apply=True)

    assert (rep.records_total, rep.records_kept) == (5, 3)
    assert rep.removed_reasons == {"missing image": 1, "invalid or missing label": 1}
    assert "missing reference image" in {p["problem"] for p in rep.problems}
    frames = {p.name for p in (out / "refglitch" / "frames").rglob("*.jpg")}
    assert frames == {"0.jpg", "1.jpg", "2.jpg", "3.jpg"}  # shared reference copied once

    raw = {s.sample_id: s for s in RefGlitchDataset(root)}
    loaded = list(RefGlitchDataset(out / "refglitch"))
    assert [s.sample_id for s in loaded] == ["refglitch_0", "refglitch_2", "refglitch_3"]
    for s in loaded:
        r = raw[s.sample_id]
        assert (s.is_glitched, s.glitch_type) == (r.is_glitched, r.glitch_type)
        assert s.image_path.exists()
    assert loaded[0].metadata["source_category"] == "missing_obj"
    assert loaded[0].load_reference_image() is not None
    assert loaded[2].reference_image_path is None


@pytest.mark.parametrize(
    "make,name", [(make_glitchbench, "glitchbench"), (make_refglitch, "refglitch")]
)
def test_dry_run_writes_nothing_but_predicts_size(tmp_path, make, name):
    root = tmp_path / "raw" / name
    make(root)
    dry = filter_dataset(name, root, tmp_path / "out")
    assert not (tmp_path / "out").exists()
    real = filter_dataset(name, root, tmp_path / "out", apply=True)
    assert dry.to_dict() == {**real.to_dict(), "applied": False}


def test_refuses_unsafe_or_existing_outputs(tmp_path):
    root = tmp_path / "raw" / "refglitch"
    make_refglitch(root)
    for bad in (tmp_path / "raw", root, root / "sub", tmp_path / "raw" / "filtered"):
        with pytest.raises(FilterError):
            filter_dataset("refglitch", root, bad, apply=True)

    out = tmp_path / "out"
    filter_dataset("refglitch", root, out, apply=True)
    with pytest.raises(FilterError, match="already exists"):
        filter_dataset("refglitch", root, out, apply=True)
    filter_dataset("refglitch", root, out, apply=True, overwrite=True)

    foreign = tmp_path / "other" / "refglitch"
    put(foreign / "precious.txt", b"mine")
    with pytest.raises(FilterError, match="not created by"):
        filter_dataset("refglitch", root, tmp_path / "other", apply=True, overwrite=True)
    assert (foreign / "precious.txt").exists()


def test_missing_raw_dataset_raises(tmp_path):
    with pytest.raises(FilterError):
        filter_dataset("videogameqa", tmp_path / "nope", tmp_path / "out")


@pytest.mark.parametrize("fmt", ["GIF", "PNG", "WEBP"])
def test_animated_images_rejected(fmt):
    assert is_static_image(animated_bytes(fmt))[0] is None
    assert is_static_image(image_bytes("PNG"))[0] == ".png"


def load_cli():
    path = Path(__file__).resolve().parent.parent / "scripts" / "filter_datasets.py"
    spec = importlib.util.spec_from_file_location("filter_datasets", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_cli_summary_report_and_exit_codes(tmp_path, capsys):
    cli = load_cli()
    raw, out = tmp_path / "raw", tmp_path / "out"
    args = ["--raw-dir", str(raw), "--output-dir", str(out)]
    assert cli.main(args) == 2  # nothing to filter

    make_refglitch(raw / "refglitch")
    assert cli.main(args) == 1  # broken references reported
    text = capsys.readouterr().out
    assert "DRY RUN" in text and "refglitch" in text and "kf/gone.jpg" in text
    assert "SKIPPED" in text
    assert not out.exists()

    assert cli.main([*args, "--apply"]) == 1
    saved = json.loads((out / "filter_report.json").read_text())
    assert saved["datasets"]["refglitch"]["records_kept"] == 3
