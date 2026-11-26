"""Synthetic test fixtures generator for rapid testing and dry runs without downloading gigabytes."""

import json
from pathlib import Path
from typing import List

from PIL import Image, ImageDraw

from spot_the_glitch.analysis.taxonomy import GlitchCategory
from spot_the_glitch.datasets.base import BaseGlitchDataset, GlitchSample


def create_clean_gameplay_frame(width: int = 400, height: int = 300) -> Image.Image:
    """Generate a synthetic clean gameplay frame: ground plane, sky, player rectangle, and clean HUD."""
    img = Image.new("RGB", (width, height), color=(135, 206, 235))  # Sky blue
    draw = ImageDraw.Draw(img)

    # Ground
    draw.rectangle([0, int(height * 0.65), width, height], fill=(34, 139, 34))  # Grass green

    # Character / player
    px, py = int(width * 0.45), int(height * 0.50)
    draw.rectangle([px, py, px + 30, py + 50], fill=(65, 105, 225))  # Blue player body
    draw.ellipse([px + 5, py - 20, px + 25, py], fill=(255, 222, 173))  # Head

    # Clean HUD (Top Left health bar)
    draw.rectangle([15, 15, 120, 30], fill=(50, 50, 50))
    draw.rectangle([17, 17, 100, 28], fill=(0, 220, 0))  # Green health

    # Clean Minimap (Bottom Right)
    draw.rectangle(
        [width - 60, height - 60, width - 10, height - 10],
        fill=(20, 20, 20),
        outline=(200, 200, 200),
    )
    return img


def create_clipping_glitch_frame(width: int = 400, height: int = 300) -> Image.Image:
    """Generate a screenshot with character clipping partially through a solid wall/ground."""
    img = create_clean_gameplay_frame(width, height)
    draw = ImageDraw.Draw(img)

    # Draw solid wall
    wx = int(width * 0.40)
    draw.rectangle([wx, int(height * 0.3), wx + 60, height], fill=(139, 69, 19))  # Brown solid wall

    # Character clips halfway inside wall with visible penetration
    px, py = wx + 15, int(height * 0.50)
    draw.rectangle(
        [px, py, px + 25, py + 45], fill=(220, 20, 60)
    )  # Red glitched character stuck inside wall
    return img


def create_animation_glitch_frame(width: int = 400, height: int = 300) -> Image.Image:
    """Generate a screenshot showing a broken character T-pose / unnatural skeletal dislocation."""
    img = create_clean_gameplay_frame(width, height)
    draw = ImageDraw.Draw(img)

    # Inverted / rigid T-pose stick arms stretched across screen
    px, py = int(width * 0.45), int(height * 0.50)
    draw.rectangle([px, py, px + 25, py + 50], fill=(70, 70, 70))
    draw.line(
        [px - 50, py + 10, px + 75, py + 10], fill=(255, 0, 0), width=6
    )  # Broken outstretched T-pose bar
    draw.line(
        [px + 10, py + 45, px + 50, py + 10], fill=(255, 0, 0), width=5
    )  # Inverted dislocated leg
    return img


def create_texture_glitch_frame(width: int = 400, height: int = 300) -> Image.Image:
    """Generate a screenshot with missing texture (magenta/black checkerboard placeholder)."""
    img = create_clean_gameplay_frame(width, height)
    draw = ImageDraw.Draw(img)

    # Missing texture checkerboard over the ground
    block_size = 20
    start_y = int(height * 0.65)
    for y in range(start_y, height, block_size):
        for x in range(0, width, block_size):
            color = (255, 0, 255) if ((x // block_size + y // block_size) % 2 == 0) else (0, 0, 0)
            draw.rectangle([x, y, x + block_size, y + block_size], fill=color)
    return img


def create_ui_glitch_frame(width: int = 400, height: int = 300) -> Image.Image:
    """Generate a screenshot with corrupted / overlapping UI elements."""
    img = create_clean_gameplay_frame(width, height)
    draw = ImageDraw.Draw(img)

    # Overlapping glitched HUD elements across center of screen
    for offset in [0, 10, 20, 30]:
        draw.rectangle(
            [100 + offset, 80 + offset, 280 + offset, 110 + offset], outline=(255, 255, 0), width=2
        )
        draw.text((105 + offset, 85 + offset), "ERR_UI_NULL_FONT_TEXTURE_OVERLAP", fill=(255, 0, 0))
    return img


def generate_sample_fixtures(output_dir: Path) -> List[GlitchSample]:
    """Generate sample images and metadata JSON in output_dir."""
    output_dir.mkdir(parents=True, exist_ok=True)

    samples_data = [
        (
            "clean_01.png",
            create_clean_gameplay_frame(),
            False,
            GlitchCategory.CLEAN,
            "Normal clean gameplay with expected geometry and HUD.",
        ),
        (
            "clean_02.png",
            create_clean_gameplay_frame(),
            False,
            GlitchCategory.CLEAN,
            "Normal gameplay scene without glitches.",
        ),
        (
            "glitch_clipping_01.png",
            create_clipping_glitch_frame(),
            True,
            GlitchCategory.CLIPPING,
            "Character model penetrates solid brown boundary wall.",
        ),
        (
            "glitch_clipping_02.png",
            create_clipping_glitch_frame(),
            True,
            GlitchCategory.CLIPPING,
            "Mesh clipping through environmental obstacle.",
        ),
        (
            "glitch_animation_01.png",
            create_animation_glitch_frame(),
            True,
            GlitchCategory.ANIMATION_POSE,
            "Character in broken rigid T-pose with dislocated limb.",
        ),
        (
            "glitch_texture_01.png",
            create_texture_glitch_frame(),
            True,
            GlitchCategory.TEXTURE,
            "Missing terrain texture rendered as magenta/black checkerboard.",
        ),
        (
            "glitch_ui_01.png",
            create_ui_glitch_frame(),
            True,
            GlitchCategory.UI,
            "Overlapping corrupted HUD text boxes covering view.",
        ),
    ]

    clean_ref_path = output_dir / "clean_reference.png"
    create_clean_gameplay_frame().save(clean_ref_path)

    samples: List[GlitchSample] = []
    metadata_list = []

    for filename, img, is_glitched, cat, desc in samples_data:
        file_path = output_dir / filename
        img.save(file_path)

        sample = GlitchSample(
            sample_id=Path(filename).stem,
            image_path=file_path,
            is_glitched=is_glitched,
            glitch_type=cat,
            game_name="SyntheticGame-Sandbox",
            reference_image_path=clean_ref_path,
            description=desc,
            metadata={"synthetic": True},
        )
        samples.append(sample)
        rec = sample.to_dict()
        # Store portable relative filenames so metadata.json works from any working directory
        rec["image_path"] = filename
        rec["reference_image_path"] = clean_ref_path.name
        metadata_list.append(rec)

    # Write metadata.json
    with open(output_dir / "metadata.json", "w") as f:
        json.dump(metadata_list, f, indent=2)

    return samples


class SampleGlitchDataset(BaseGlitchDataset):
    """Dataset loader for synthetic/sample benchmark data."""

    def _load(self) -> None:
        metadata_file = self.root_dir / "metadata.json"
        if not metadata_file.exists():
            # Auto-generate if missing
            self._samples = generate_sample_fixtures(self.root_dir)
            return

        with open(metadata_file, "r") as f:
            records = json.load(f)

        def _resolve_path(raw_path: str) -> Path:
            path = Path(raw_path)
            if path.is_absolute():
                return path if path.exists() else self.root_dir / path.name
            joined = self.root_dir / path
            if joined.exists():
                return joined
            if path.exists():
                return path
            return self.root_dir / path.name

        for rec in records:
            ref_path = (
                _resolve_path(rec["reference_image_path"])
                if rec.get("reference_image_path")
                else None
            )
            sample = GlitchSample(
                sample_id=rec["sample_id"],
                image_path=_resolve_path(rec["image_path"]),
                is_glitched=rec["is_glitched"],
                glitch_type=GlitchCategory.from_str(rec["glitch_type"]),
                game_name=rec.get("game_name", "SyntheticGame"),
                reference_image_path=ref_path,
                description=rec.get("description"),
                metadata=rec.get("metadata", {}),
            )
            self._samples.append(sample)
