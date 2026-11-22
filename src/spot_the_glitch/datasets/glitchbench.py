"""GlitchBench dataset loader (CVPR 2024).

Note: The official GlitchBench test set is images-only with labels withheld for competitive
evaluation. This loader supports loading the image pool directly, and optionally loading
team-annotated or local ground-truth labels if provided.
"""

import json
from typing import Dict

from spot_the_glitch.analysis.taxonomy import GlitchCategory
from spot_the_glitch.datasets.base import BaseGlitchDataset, GlitchSample


class GlitchBenchDataset(BaseGlitchDataset):
    """Loader for GlitchBench dataset.

    Expected directory structure:
    data/raw/glitchbench/
        ├── images/
        │   ├── 001.png
        │   └── ...
        └── labels.json (optional, local team annotations)
    """

    def _load(self) -> None:
        images_dir = self.root_dir / "images"
        if not images_dir.exists():
            images_dir = self.root_dir

        if not images_dir.exists():
            return

        # Check for optional local annotations
        labels_map: Dict[str, dict] = {}
        for candidate in [
            self.root_dir / "labels.json",
            self.root_dir / f"{self.split}_labels.json",
        ]:
            if candidate.exists():
                with open(candidate, "r") as f:
                    raw = json.load(f)
                    if isinstance(raw, list):
                        labels_map = {
                            item["image_name"]: item for item in raw if "image_name" in item
                        }
                    elif isinstance(raw, dict):
                        labels_map = raw
                break

        # Scan image files
        valid_exts = {".png", ".jpg", ".jpeg", ".webp"}
        image_files = sorted([p for p in images_dir.iterdir() if p.suffix.lower() in valid_exts])

        for p in image_files:
            ann = labels_map.get(p.name, {})
            # If labels are withheld, default is_glitched to True (as GlitchBench focuses on glitches)
            # or use annotated value
            is_glitched = ann.get("is_glitched", True)
            raw_category = ann.get("category", "")
            glitch_type = (
                GlitchCategory.from_str(raw_category) if raw_category else GlitchCategory.OTHER
            )

            sample = GlitchSample(
                sample_id=p.stem,
                image_path=p,
                is_glitched=is_glitched,
                glitch_type=glitch_type,
                game_name=ann.get("game", "UnknownGame"),
                reference_image_path=None,
                description=ann.get("description", "GlitchBench unlabelled test image"),
                metadata={"labels_withheld": len(labels_map) == 0, **ann},
            )
            self._samples.append(sample)
