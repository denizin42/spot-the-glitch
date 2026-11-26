"""Spot the Glitch: Benchmarking Vision-Language Models for Automated Game Visual QA.

CS440 Group 2 - Target: UISE 2027
"""

__version__ = "1.2.0"


def format_semver_tag(version: str = __version__) -> str:
    """Ensure a semantic version string is prefixed with 'v' (e.g. 'v0.2.0')."""
    clean = version.strip()
    return clean if clean.startswith("v") else f"v{clean}"
