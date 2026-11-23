"""VideoGameQA-Bench dataset loader (NeurIPS 2025).

Supports loading visual QA samples containing scene integrity, regression pairs,
character detail glitches, and UI bugs.
"""

import json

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
            # If dataset has not been downloaded yet, return empty
            return

        with open(ann_file, "r") as f:
            data = json.load(f)

        # VideoGameQA-Bench can be list of items or dict with "samples"
        items = data if isinstance(data, list) else data.get("samples", [])
        images_dir = self.root_dir / "images"

        base_img_dir = images_dir if images_dir.exists() else self.root_dir
        for idx, item in enumerate(items):
            img_name = item.get("image") or item.get("image_path") or item.get("file_name")
            if not img_name:
                continue

            img_path = base_img_dir / str(img_name)
            raw_flag = item["is_glitched"] if "is_glitched" in item else item.get("has_bug", False)
            is_glitched = bool(raw_flag)

            if not is_glitched:
                glitch_type = GlitchCategory.CLEAN
            else:
                raw_cat = (
                    item.get("glitch_type")
                    or item.get("bug_type")
                    or item.get("category")
                    or "unknown"
                )
                glitch_type = GlitchCategory.from_str(str(raw_cat))

            sample_id = str(item.get("id") or item.get("sample_id") or f"vgqa_{idx}")
            game_name = str(item.get("game") or item.get("game_name") or "Unknown")
            self._samples.append(
                GlitchSample(
                    sample_id=sample_id,
                    image_path=img_path,
                    is_glitched=is_glitched,
                    glitch_type=glitch_type,
                    game_name=game_name,
                    description=item.get("description") or item.get("question"),
                    metadata=item,
                )
            )

