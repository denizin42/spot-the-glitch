"""RefGlitch dataset loader (RefGlitch-Bench 2026).

Supports reference-based glitch detection where each test sample is paired
with a preceding or canonical clean reference frame.
"""

import json

from spot_the_glitch.analysis.taxonomy import GlitchCategory
from spot_the_glitch.datasets.base import BaseGlitchDataset, GlitchSample


def _parse_bool_label(val: object) -> bool:
    """Safely parse boolean or string label values without treating 'false'/'0'/'clean' as True."""
    if isinstance(val, bool):
        return val
    if isinstance(val, (int, float)):
        return bool(val)
    if isinstance(val, str):
        norm = val.strip().lower()
        if norm in {"false", "0", "no", "clean", "normal", "none", ""}:
            return False
        return True
    return bool(val)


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

        records = []
        if pairs_file.exists():
            with open(pairs_file, "r", encoding="utf-8") as f:
                data = json.load(f)
            records = data if isinstance(data, list) else data.get("pairs", [])
        else:
            jsonl_candidates = [
                self.root_dir / f"{self.split}.jsonl",
                self.root_dir / "godot_all_1000samples.jsonl",
                *sorted(self.root_dir.glob("*.jsonl")),
            ]
            jsonl_file = next((p for p in jsonl_candidates if p.exists()), None)
            if jsonl_file is None:
                return
            with open(jsonl_file, "r", encoding="utf-8") as f:
                for line in f:
                    stripped = line.strip()
                    if stripped:
                        records.append(json.loads(stripped))

        frames_dir = self.root_dir / "frames"

        base_frames_dir = frames_dir if frames_dir.exists() else self.root_dir
        for idx, rec in enumerate(records):
            test_name = rec.get("test_frame") or rec.get("test_path") or rec.get("image")
            if not test_name:
                continue

            ref_name = (
                rec.get("reference_frame") or rec.get("ref_path") or rec.get("clean_frame")
            )
            test_path = base_frames_dir / str(test_name)
            ref_path = (base_frames_dir / str(ref_name)) if ref_name else None

            if "is_glitched" in rec:
                is_glitched = _parse_bool_label(rec["is_glitched"])
            elif "label" in rec:
                is_glitched = _parse_bool_label(rec["label"])
            else:
                is_glitched = True

            if not is_glitched:
                glitch_type = GlitchCategory.CLEAN
            else:
                raw_cat = (
                    rec.get("glitch_category")
                    or rec.get("glitch_type")
                    or rec.get("class")
                    or "other"
                )
                glitch_type = GlitchCategory.from_str(str(raw_cat))

            self._samples.append(
                GlitchSample(
                    sample_id=str(rec.get("id") or rec.get("sample_id") or f"refglitch_{idx}"),
                    image_path=test_path,
                    is_glitched=is_glitched,
                    glitch_type=glitch_type,
                    game_name=str(rec.get("game") or rec.get("game_name") or "Unknown"),
                    reference_image_path=ref_path,
                    description=rec.get("description"),
                    metadata=rec,
                )
            )
