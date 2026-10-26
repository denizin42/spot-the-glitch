"""RefGlitch dataset loader (RefGlitch-Bench 2026).

Supports reference-based glitch detection where each test sample is paired
with a preceding or canonical clean reference frame.
"""

import json
from pathlib import Path
from typing import Optional, Union

from spot_the_glitch.analysis.taxonomy import GlitchCategory
from spot_the_glitch.datasets.base import BaseGlitchDataset, GlitchSample


class RefGlitchDataset(BaseGlitchDataset):
    """Loader for RefGlitch-Bench dataset.

    Expected directory structure:
    data/raw/refglitch/
        ├── pairs.json
        └── frames/
            ├── clean_001.png
            ├── glitched_001.png
            └── ...
    """

    def _load(self) -> None:
        pairs_file = self.root_dir / f"{self.split}_pairs.json"
        if not pairs_file.exists():
            pairs_file = self.root_dir / "pairs.json"

        if not pairs_file.exists():
            return

        with open(pairs_file, "r") as f:
            data = json.load(f)

        records = data if isinstance(data, list) else data.get("pairs", [])
        frames_dir = self.root_dir / "frames"

        for rec in records:
            test_name = rec.get("test_frame") or rec.get("image")
            ref_name = rec.get("reference_frame") or rec.get("clean_frame")

            test_path = frames_dir / test_name if frames_dir.exists() else self.root_dir / test_name
            ref_path = None
            if ref_name:
                ref_path = frames_dir / ref_name if frames_dir.exists() else self.root_dir / ref_name

            is_glitched = rec.get("is_glitched", True)
            raw_category = rec.get("glitch_category") or rec.get("category") or rec.get("type", "")
            glitch_type = GlitchCategory.from_str(raw_category) if is_glitched else GlitchCategory.CLEAN

            sample = GlitchSample(
                sample_id=str(rec.get("id", Path(test_name).stem if test_name else len(self._samples))),
                image_path=test_path,
                is_glitched=is_glitched,
                glitch_type=glitch_type,
                game_name=rec.get("game_title", rec.get("game", "UnknownGame")),
                reference_image_path=ref_path,
                description=rec.get("description", rec.get("glitch_description")),
                metadata=rec,
            )
            self._samples.append(sample)
