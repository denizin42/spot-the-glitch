"""Image processing utilities for game screenshot QA."""

import base64
import io
from pathlib import Path
from typing import Union

from PIL import Image


def load_image(source: Union[str, Path, Image.Image]) -> Image.Image:
    """Load an image from file path or return existing PIL Image."""
    if isinstance(source, Image.Image):
        return source.convert("RGB")
    path = Path(source)
    if not path.exists():
        raise FileNotFoundError(f"Image not found at: {path}")
    with Image.open(path) as img:
        return img.convert("RGB")


def resize_with_aspect(image: Image.Image, max_dim: int = 1024) -> Image.Image:
    """Resize image preserving aspect ratio so largest dimension <= max_dim."""
    w, h = image.size
    if max(w, h) <= max_dim:
        return image
    scale = max_dim / float(max(w, h))
    new_w, new_h = int(w * scale), int(h * scale)
    return image.resize((new_w, new_h), Image.Resampling.LANCZOS)


def image_to_base64(image: Union[str, Path, Image.Image], format: str = "JPEG") -> str:
    """Convert an image to a base64 encoded string."""
    img = load_image(image)
    buffer = io.BytesIO()
    img.save(buffer, format=format)
    return base64.b64encode(buffer.getvalue()).decode("utf-8")


def get_image_bytes(image: Union[str, Path, Image.Image], format: str = "JPEG") -> bytes:
    """Convert an image to raw bytes."""
    img = load_image(image)
    buffer = io.BytesIO()
    img.save(buffer, format=format)
    return buffer.getvalue()
