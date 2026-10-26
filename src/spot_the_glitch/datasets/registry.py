"""Dataset registry and factory loader."""

from pathlib import Path
from typing import Dict, Type, Union

from spot_the_glitch.datasets.base import BaseGlitchDataset
from spot_the_glitch.datasets.glitchbench import GlitchBenchDataset
from spot_the_glitch.datasets.refglitch import RefGlitchDataset
from spot_the_glitch.datasets.synthetic_fixtures import SampleGlitchDataset
from spot_the_glitch.datasets.videogameqa import VideoGameQABenchDataset

DATASET_REGISTRY: Dict[str, Type[BaseGlitchDataset]] = {
    "sample": SampleGlitchDataset,
    "synthetic": SampleGlitchDataset,
    "videogameqa": VideoGameQABenchDataset,
    "videogameqa_bench": VideoGameQABenchDataset,
    "glitchbench": GlitchBenchDataset,
    "refglitch": RefGlitchDataset,
}


def get_dataset(
    name: str,
    root_dir: Union[str, Path] = None,
    split: str = "test",
) -> BaseGlitchDataset:
    """Instantiate a dataset by its registered name."""
    norm_name = name.lower().replace("-", "_")
    if norm_name not in DATASET_REGISTRY:
        raise KeyError(
            f"Unknown dataset '{name}'. Available: {list(DATASET_REGISTRY.keys())}"
        )

    if root_dir is None:
        # Default fallback paths
        defaults = {
            "sample": Path("data/sample_data"),
            "synthetic": Path("data/sample_data"),
            "videogameqa": Path("data/raw/videogameqa"),
            "videogameqa_bench": Path("data/raw/videogameqa"),
            "glitchbench": Path("data/raw/glitchbench"),
            "refglitch": Path("data/raw/refglitch"),
        }
        root_dir = defaults.get(norm_name, Path("data") / norm_name)

    cls = DATASET_REGISTRY[norm_name]
    return cls(root_dir=Path(root_dir), split=split)
