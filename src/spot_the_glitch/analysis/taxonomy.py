"""Glitch taxonomy definitions and classification helpers for visual QA."""

from enum import Enum
from typing import List, Optional


class GlitchCategory(str, Enum):
    """Primary glitch taxonomy categories for game QA."""

    CLIPPING = "clipping"
    ANIMATION_POSE = "animation_pose"
    TEXTURE = "texture"
    UI = "ui"
    CLEAN = "clean"
    OTHER = "other"

    @classmethod
    def from_str(cls, val: Optional[str]) -> "GlitchCategory":
        """Convert an arbitrary string into a standardized GlitchCategory."""
        if not val:
            return cls.OTHER
        normalized = val.strip().lower().replace("-", "_").replace(" ", "_")

        # Direct match
        for member in cls:
            if normalized == member.value:
                return member

        # Keyword heuristics
        if any(
            w in normalized
            for w in [
                "clip",
                "intersect",
                "fall_through",
                "penetrat",
                "float",
                "collision",
                "physics",
                "spawn",
            ]
        ):
            return cls.CLIPPING
        if any(
            w in normalized
            for w in ["t_pose", "a_pose", "pose", "animat", "ragdoll", "rigging", "joint"]
        ):
            return cls.ANIMATION_POSE
        if any(
            w in normalized
            for w in [
                "texture",
                "checkerboard",
                "purple",
                "magenta",
                "uv",
                "shading",
                "flicker",
                "rendering",
            ]
        ):
            return cls.TEXTURE
        if any(
            w in normalized
            for w in [
                "ui",
                "hud",
                "minimap",
                "health",
                "text",
                "font",
                "crosshair",
                "user_interface",
                "camera",
                "lighting",
            ]
        ):
            return cls.UI
        if any(w in normalized for w in ["clean", "normal", "none", "no_glitch", "intended"]):
            return cls.CLEAN

        return cls.OTHER

    @property
    def display_name(self) -> str:
        names = {
            GlitchCategory.CLIPPING: "Clipping / Geometry Penetration",
            GlitchCategory.ANIMATION_POSE: "Animation / Skeleton / Pose",
            GlitchCategory.TEXTURE: "Texture / Material / Shading",
            GlitchCategory.UI: "UI / HUD Artifacts",
            GlitchCategory.CLEAN: "Clean / Normal Gameplay",
            GlitchCategory.OTHER: "Other / Semantic Bugs",
        }
        return names.get(self, self.value)

    @classmethod
    def benchmark_glitch_types(cls) -> List["GlitchCategory"]:
        """Returns the 4 core glitch categories targeted in failure analysis."""
        return [cls.CLIPPING, cls.ANIMATION_POSE, cls.TEXTURE, cls.UI]
