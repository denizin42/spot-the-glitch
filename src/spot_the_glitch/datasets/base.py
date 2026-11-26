"""Base dataset abstractions and sample representations."""

import random
from abc import ABC, abstractmethod
from collections import defaultdict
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
        """Filter samples matching a specific glitch category."""

        glitch_samples = []

        for sample in self.samples:
            if sample.glitch_type == glitch_type:
                glitch_samples.append(sample)

        return glitch_samples

    def get_distribution(self) -> dict[str, int]:
        """Return counts of clean vs. glitched and breakdown by category."""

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
        """Split dataset into stratified (train_samples, test_samples) without data leakage."""

        if not (0.0 < train_ratio < 1.0):
            raise ValueError()
        groups = defaultdict(list)
        for sample in self._samples:
            groups[sample.glitch_type].append(sample)
        rng = random.Random(random_seed)
        train_samples, test_samples = [], []
        for group in groups.values():
            rng.shuffle(group)
            split_idx = (max(1, min(len(group) - 1, int(len(group) * train_ratio)))
                            if len(group) > 1
                            else 0
                        )
            train_samples.extend(group[:split_idx])
            test_samples.extend(group[split_idx:])
        return train_samples, test_samples


def stratified_subsample(
    samples: List[GlitchSample],
    limit: Optional[int],
    random_seed: int = 42,
) -> List[GlitchSample]:
    """Return a deterministic stratified subset of at most `limit` samples by glitch_type."""
    if limit is None or limit <= 0 or limit >= len(samples):
        return list(samples)

    groups: Dict[GlitchCategory, List[GlitchSample]] = defaultdict(list)
    for sample in samples:
        groups[sample.glitch_type].append(sample)

    rng = random.Random(random_seed)
    total = len(samples)
    quotas: Dict[GlitchCategory, int] = {}
    remainders: List[Tuple[float, GlitchCategory]] = []

    for cat, group in groups.items():
        exact = (len(group) / total) * limit
        base_take = int(exact)
        quotas[cat] = base_take
        remainders.append((exact - base_take, cat))

    remaining = limit - sum(quotas.values())
    for _, cat in sorted(remainders, key=lambda pair: (-pair[0], pair[1].value)):
        if remaining <= 0:
            break
        if quotas[cat] < len(groups[cat]):
            quotas[cat] += 1
            remaining -= 1

    selected: List[GlitchSample] = []
    for cat in sorted(groups.keys(), key=lambda c: c.value):
        group_copy = list(groups[cat])
        rng.shuffle(group_copy)
        selected.extend(group_copy[: quotas[cat]])

    rng.shuffle(selected)
    return selected


def balanced_category_subsample(
    samples: List[GlitchSample],
    per_category: int = 21,
    categories: Optional[List[GlitchCategory]] = None,
    random_seed: int = 42,
) -> List[GlitchSample]:
    """Select up to `per_category` deterministic random samples from each target glitch category."""
    target_cats = categories or GlitchCategory.benchmark_glitch_types()
    groups: Dict[GlitchCategory, List[GlitchSample]] = defaultdict(list)
    for sample in samples:
        if sample.glitch_type in target_cats:
            groups[sample.glitch_type].append(sample)

    rng = random.Random(random_seed)
    selected: List[GlitchSample] = []
    for cat in target_cats:
        group_copy = list(groups.get(cat, []))
        rng.shuffle(group_copy)
        selected.extend(group_copy[:per_category])
    return selected
