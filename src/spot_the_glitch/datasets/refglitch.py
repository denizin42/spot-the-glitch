"""RefGlitch dataset loader (RefGlitch-Bench 2026).

Supports reference-based glitch detection where each test sample is paired
with a preceding or canonical clean reference frame.
"""

import json

from spot_the_glitch.datasets.base import BaseGlitchDataset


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

        # TODO (Issue #1 / Issue #4 - RefGlitch Paired Frame Loader):
        # Iterate over `records` and populate `self._samples` with paired `GlitchSample` objects:
        # 1. Extract `test_name = rec.get("test_frame") or rec.get("image")` (skip if `None`).
        # 2. Extract `ref_name = rec.get("reference_frame") or rec.get("clean_frame")` for reference-based VLM prompting.
        # 3. Resolve `test_path` and `ref_path` inside `frames_dir` (if it exists) or `self.root_dir`.
        # 4. Map `is_glitched` and `glitch_category` -> `GlitchCategory` and append `GlitchSample` to `self._samples`.
        _ = (records, frames_dir)
        raise NotImplementedError("TODO (Issue #1): Implement RefGlitchDataset._load")
