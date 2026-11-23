"""Base dataset abstractions and sample representations."""

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional, Tuple, Union

from PIL import Image

from spot_the_glitch.analysis.taxonomy import GlitchCategory
from spot_the_glitch.utils.image_utils import load_image


@dataclass
class GlitchSample:
    """Represents a single benchmark item for game QA glitch detection."""

    sample_id: str
    image_path: Path
    is_glitched: bool
    glitch_type: GlitchCategory
    game_name: str = "Unknown"
    reference_image_path: Optional[Path] = None
    description: Optional[str] = None
    metadata: Dict[str, Any] = field(default_factory=dict)

    def load_image(self) -> Image.Image:
        """Load the test image into a PIL Image."""
        return load_image(self.image_path)

    def load_reference_image(self) -> Optional[Image.Image]:
        """Load the reference clean image if present (for RefGlitch pairwise evaluation)."""
        if self.reference_image_path and self.reference_image_path.exists():
            return load_image(self.reference_image_path)
        return None

    def to_dict(self) -> Dict[str, Any]:
        return {
            "sample_id": self.sample_id,
            "image_path": str(self.image_path),
            "is_glitched": self.is_glitched,
            "glitch_type": self.glitch_type.value,
            "game_name": self.game_name,
            "reference_image_path": str(self.reference_image_path)
            if self.reference_image_path
            else None,
            "description": self.description,
            "metadata": self.metadata,
        }


class BaseGlitchDataset(ABC):
    """Abstract base class for glitch detection benchmarks."""

    def __init__(self, root_dir: Union[str, Path], split: str = "test"):
        self.root_dir = Path(root_dir)
        self.split = split
        self._samples: List[GlitchSample] = []
        self._load()

    @abstractmethod
    def _load(self) -> None:
        """Parse dataset files and populate self._samples."""
        pass

    def __len__(self) -> int:
        return len(self._samples)

    def __getitem__(self, idx: int) -> GlitchSample:
        return self._samples[idx]

    def __iter__(self) -> Iterator[GlitchSample]:
        return iter(self._samples)

    @property
    def samples(self) -> List[GlitchSample]:
        return self._samples

    def filter_by_glitch_type(self, glitch_type: GlitchCategory) -> List[GlitchSample]:
        """Filter samples matching a specific glitch category.

        TODO (Issue #1 - Dataset Filtering):
            Return a list of all `GlitchSample` objects in `self._samples` whose
            `sample.glitch_type == glitch_type`.
        """
        glitch_samples = []

        for sample in self.samples:
            if sample.glitch_type == glitch_type:
                glitch_samples.append(sample)
        return glitch_samples

    def get_distribution(self) -> Dict[str, int]:
        """Return counts of clean vs. glitched and breakdown by category.

        TODO (Issue #1 - Dataset Distribution):
            Build and return a dictionary containing:
            - Every `cat.value` in `GlitchCategory` mapped to its integer sample count
            - `"total_clean"`: count of samples where `not s.is_glitched`
            - `"total_glitched"`: count of samples where `s.is_glitched`
            - `"total_samples"`: total number of samples (`len(self._samples)`)
        """
        total_clean = 0
        total_glitched = 0

        for sample in self.samples:
            if not sample.is_glitched:
                total_clean += 1
            else:
                total_glitched += 1

        category_value = {
            "total_clean": total_clean,
            "total_glitched": total_glitched,
            "total_samples": len(self.samples),
        }

        return category_value

    def stratified_split(
        self, train_ratio: float = 0.20, random_seed: int = 42
    ) -> Tuple[List[GlitchSample], List[GlitchSample]]:
        """Split dataset into stratified (train_samples, test_samples) without data leakage.

        TODO (Issue #1 / Issue #2 - Stratified Splitting):
            1. Validate `0.0 < train_ratio < 1.0` (raise `ValueError` otherwise).
            2. Group `self._samples` by `s.glitch_type` (or `s.is_glitched`) so class ratios
               are preserved across splits.
            3. Shuffle each group deterministically using `random.Random(random_seed)`.
            4. Partition each group into `(train_samples, test_samples)` with zero overlap.
        """

        if 0.0 < train_ratio < 1.0:
            return ()
        else:
            raise ValueError()
