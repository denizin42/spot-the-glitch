"""Datasets module for glitch detection benchmarks."""

from spot_the_glitch.datasets.base import BaseGlitchDataset, GlitchSample
from spot_the_glitch.datasets.glitchbench import GlitchBenchDataset
from spot_the_glitch.datasets.refglitch import RefGlitchDataset
from spot_the_glitch.datasets.registry import get_dataset
from spot_the_glitch.datasets.synthetic_fixtures import SampleGlitchDataset
from spot_the_glitch.datasets.videogameqa import VideoGameQABenchDataset

__all__ = [
    "BaseGlitchDataset",
    "GlitchSample",
    "SampleGlitchDataset",
    "VideoGameQABenchDataset",
    "GlitchBenchDataset",
    "RefGlitchDataset",
    "get_dataset",
]
