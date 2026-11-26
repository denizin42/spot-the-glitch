"""Unit tests for image loading, aspect-ratio resizing, and encoding utilities."""

import base64

import pytest
from PIL import Image

from spot_the_glitch.utils.image_utils import (
    get_image_bytes,
    image_to_base64,
    load_image,
    resize_with_aspect,
)


def test_load_image_from_pil_file_and_missing_path(tmp_path):
    raw = Image.new("RGBA", (32, 24), color=(10, 20, 30, 255))
    loaded_pil = load_image(raw)
    assert loaded_pil.mode == "RGB"
    assert loaded_pil.size == (32, 24)

    img_path = tmp_path / "frame.png"
    raw.save(img_path)
    loaded_file = load_image(img_path)
    assert loaded_file.mode == "RGB"
    assert loaded_file.size == (32, 24)

    with pytest.raises(FileNotFoundError):
        load_image(tmp_path / "does_not_exist.png")


def test_resize_with_aspect_preserves_small_and_scales_large():
    small = Image.new("RGB", (200, 100))
    assert resize_with_aspect(small, max_dim=512) is small

    large = Image.new("RGB", (1600, 800))
    resized = resize_with_aspect(large, max_dim=400)
    assert resized.size == (400, 200)


def test_image_to_base64_and_get_image_bytes():
    img = Image.new("RGB", (64, 48), color=(255, 0, 128))
    b64 = image_to_base64(img, format="JPEG")
    raw_bytes = get_image_bytes(img, format="JPEG")
    assert base64.b64decode(b64) == raw_bytes
    assert raw_bytes.startswith(b"\xff\xd8")  # JPEG magic header
