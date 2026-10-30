"""VideoGameQA-Bench dataset loader (NeurIPS 2025).

Supports loading visual QA samples containing scene integrity, regression pairs,
character detail glitches, and UI bugs.
"""

import json

from spot_the_glitch.datasets.base import BaseGlitchDataset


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

        # TODO (Issue #1 - VideoGameQA-Bench Loader):
        # Iterate over `items` and populate `self._samples` with `GlitchSample` instances:
        # 1. Extract image filename from `item.get("image") or item.get("image_path") or item.get("file_name")`.
        #    Guard against `None` filenames (`if not img_name: continue`).
        # 2. Resolve `img_path` under `images_dir` (if it exists) or `self.root_dir`.
        # 3. Map `has_bug` / `is_glitched` -> `bool`, and `bug_type` / `category` -> `GlitchCategory.from_str(...)`
        #    (or `GlitchCategory.CLEAN` when not glitched).
        # 4. Append each constructed `GlitchSample` to `self._samples`.
        _ = (items, images_dir)
        raise NotImplementedError("TODO (Issue #1): Implement VideoGameQABenchDataset._load")
