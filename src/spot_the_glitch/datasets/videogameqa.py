"""VideoGameQA-Bench dataset loader (NeurIPS 2025).

Supports loading visual QA samples containing scene integrity, regression pairs,
character detail glitches, and UI bugs.
"""

import json
from pathlib import Path
from typing import Optional, Union

from spot_the_glitch.analysis.taxonomy import GlitchCategory
from spot_the_glitch.datasets.base import BaseGlitchDataset, GlitchSample


class VideoGameQABenchDataset(BaseGlitchDataset):
    """Loader for VideoGameQA-Bench dataset.

    Expected directory structure:
    data/raw/videogameqa/
        ├── annotations/
        │   ├── train.json
        │   └── test.json
        └── images/
            ├── game1_001.png
            └── ...
    """

    def _load(self) -> None:
        annotations_dir = self.root_dir / "annotations"
        ann_file = annotations_dir / f"{self.split}.json"
        if not ann_file.exists():
            # Check root dir directly as fallback
            ann_file = self.root_dir / f"{self.split}.json"

        if not ann_file.exists():
            # If dataset has not been downloaded yet, provide helpful message
            return

        with open(ann_file, "r") as f:
            data = json.load(f)

        # VideoGameQA-Bench can be list of items or dict with "samples"
        items = data if isinstance(data, list) else data.get("samples", [])

        images_dir = self.root_dir / "images"

        for item in items:
            img_name = item.get("image") or item.get("image_path") or item.get("file_name")
            img_path = images_dir / img_name if images_dir.exists() else self.root_dir / img_name

            # Determine glitch status & category
            is_glitched = item.get("has_bug", item.get("is_glitched", False))
            raw_type = item.get("bug_type") or item.get("category") or item.get("task_type", "")
            glitch_type = GlitchCategory.from_str(raw_type) if is_glitched else GlitchCategory.CLEAN

            ref_img_name = item.get("reference_image") or item.get("clean_image")
            ref_path = None
            if ref_img_name:
                ref_path = images_dir / ref_img_name if images_dir.exists() else self.root_dir / ref_img_name

            sample = GlitchSample(
                sample_id=str(item.get("id", Path(img_name).stem if img_name else len(self._samples))),
                image_path=img_path,
                is_glitched=is_glitched,
                glitch_type=glitch_type,
                game_name=item.get("game_title", item.get("game", "UnknownGame")),
                reference_image_path=ref_path,
                description=item.get("question") or item.get("description"),
                metadata=item,
            )
            self._samples.append(sample)
