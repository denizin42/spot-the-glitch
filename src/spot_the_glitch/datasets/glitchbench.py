"""GlitchBench dataset loader (CVPR 2024).

Note: The official GlitchBench test set is images-only with labels withheld for competitive
evaluation. This loader supports loading the image pool directly, and optionally loading
team-annotated or local ground-truth labels if provided.
"""

import json
from pathlib import Path
from typing import Any, Dict

import pyarrow.parquet as pq

from spot_the_glitch.analysis.taxonomy import GlitchCategory
from spot_the_glitch.datasets.base import BaseGlitchDataset, GlitchSample


def export_glitchbench_category_labels(raw_dir: Path, filtered_dir: Path) -> Path:
    """Export GlitchBench `glitch-type` and `game` metadata from raw Parquet into `labels.json`."""
    shards = sorted((raw_dir / "data").glob("*.parquet")) or sorted(raw_dir.glob("*.parquet"))
    if not shards:
        raise FileNotFoundError(f"No GlitchBench Parquet shards found under {raw_dir}")

    labels: Dict[str, Dict[str, Any]] = {}
    for shard in shards:
        with pq.ParquetFile(shard) as pf:
            cols = [c for c in ("id", "glitch-type", "game") if c in pf.schema_arrow.names]
            if "id" not in cols or "glitch-type" not in cols:
                continue
            for rg in range(pf.num_row_groups):
                tbl = pf.read_row_group(rg, columns=cols)
                for row in tbl.to_pylist():
                    sid = str(row["id"])
                    labels[sid] = {
                        "is_glitched": True,
                        "category": str(row.get("glitch-type") or ""),
                        "game": str(row.get("game") or "UnknownGame"),
                    }

    filtered_dir.mkdir(parents=True, exist_ok=True)
    out_path = filtered_dir / "labels.json"
    out_path.write_text(json.dumps(labels, indent=2) + "\n", encoding="utf-8")
    return out_path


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
        valid_exts = {".png", ".jpg", ".jpeg", ".webp", ".bmp"}
        image_files = sorted([p for p in images_dir.iterdir() if p.suffix.lower() in valid_exts])

        for p in image_files:
            ann = labels_map.get(p.name) or labels_map.get(p.stem, {})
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
                metadata={"labels_withheld": not bool(ann), **ann},
            )
            self._samples.append(sample)
