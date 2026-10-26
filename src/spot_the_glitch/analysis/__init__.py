"""Glitch taxonomy, error analysis, and visualization tools."""

from spot_the_glitch.analysis.error_analyzer import ErrorAnalyzer, FailureReport
from spot_the_glitch.analysis.taxonomy import GlitchCategory
from spot_the_glitch.analysis.visualizer import generate_uise_latex_table, print_ascii_summary

__all__ = [
    "GlitchCategory",
    "ErrorAnalyzer",
    "FailureReport",
    "generate_uise_latex_table",
    "print_ascii_summary",
]
