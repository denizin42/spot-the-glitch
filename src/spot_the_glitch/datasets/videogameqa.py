"""VideoGameQA-Bench dataset loader (NeurIPS 2025).

Supports loading visual QA samples containing scene integrity, regression pairs,
character detail glitches, and UI bugs.
"""

import json
from pathlib import Path
from typing import Any, Dict, List

import pandas as pd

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
            parquet_files = sorted((self.root_dir / "data").glob(f"{self.split}-*.parquet"))
            if not parquet_files:
                parquet_files = sorted(self.root_dir.glob(f"{self.split}*.parquet"))
            if parquet_files:
                self._load_parquet(parquet_files)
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

    def _load_parquet(self, parquet_files: List[Path]) -> None:
        """Load image glitch/clipping samples from HuggingFace VideoGameQA-Bench Parquet shards."""
        images_dir = self.root_dir / "images"

        for pq_path in parquet_files:
            df = pd.read_parquet(pq_path)
            for idx, row in df.iterrows():
                media_type = str(row.get("media_type", "")).lower()
                if media_type not in {"image", "images"}:
                    continue

                raw_gt = row.get("ground_truth")
                gt: Dict[str, Any] = {}
                if isinstance(raw_gt, dict):
                    gt = raw_gt
                elif isinstance(raw_gt, str):
                    try:
                        parsed = json.loads(raw_gt)
                        if isinstance(parsed, dict):
                            gt = parsed
                    except json.JSONDecodeError:
                        continue

                if "glitch_detected" not in gt and "clipping_detected" not in gt:
                    continue

                raw_media = row.get("media_path")
                media_paths = list(raw_media) if raw_media is not None else []
                if not media_paths:
                    continue

                custom_id = str(row.get("custom_id") or f"vgqa_{idx}")
                first_media = str(media_paths[0])
                img_path = images_dir / custom_id / first_media
                if not img_path.exists():
                    folder = str(row.get("media_folder") or "").lstrip("./")
                    if folder.startswith("image/"):
                        folder = "images/" + folder[len("image/"):]
                    candidate = self.root_dir / folder / first_media
                    if candidate.exists():
                        img_path = candidate

                is_glitched = bool(
                    gt.get("glitch_detected", gt.get("clipping_detected", False))
                )
                raw_cats = row.get("question_categories")
                categories = [str(c) for c in (list(raw_cats) if raw_cats is not None else [])]
                if not is_glitched:
                    glitch_type = GlitchCategory.CLEAN
                elif "clipping_detected" in gt or "ClippingDetection" in categories:
                    glitch_type = GlitchCategory.CLIPPING
                else:
                    glitch_type = GlitchCategory.from_str(" ".join(categories))

                self._samples.append(
                    GlitchSample(
                        sample_id=custom_id,
                        image_path=img_path,
                        is_glitched=is_glitched,
                        glitch_type=glitch_type,
                        game_name=str(row.get("media_source") or "Unknown"),
                        description=row.get("question"),
                        metadata={
                            "question_categories": categories,
                            "ground_truth": gt,
                        },
                    )
                )

