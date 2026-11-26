"""Tests for glitch taxonomy definitions and classification."""

from spot_the_glitch.analysis.taxonomy import GlitchCategory


def test_glitch_category_from_str():
    assert GlitchCategory.from_str("clipping") == GlitchCategory.CLIPPING
    assert GlitchCategory.from_str("clip") == GlitchCategory.CLIPPING
    assert GlitchCategory.from_str("mesh_penetration") == GlitchCategory.CLIPPING
    assert GlitchCategory.from_str("t-pose") == GlitchCategory.ANIMATION_POSE
    assert GlitchCategory.from_str("ragdoll_broken") == GlitchCategory.ANIMATION_POSE
    assert GlitchCategory.from_str("missing_texture") == GlitchCategory.TEXTURE
    assert GlitchCategory.from_str("magenta_checkerboard") == GlitchCategory.TEXTURE
    assert GlitchCategory.from_str("ui_overlap") == GlitchCategory.UI
    assert GlitchCategory.from_str("hud_missing") == GlitchCategory.UI
    assert GlitchCategory.from_str("clean") == GlitchCategory.CLEAN
    assert GlitchCategory.from_str("unknown_nonsense_123") == GlitchCategory.OTHER


def test_glitch_category_maps_glitchbench_taxonomy_strings():
    assert (
        GlitchCategory.from_str("Physics, Collision, and Spawn Issues")
        == GlitchCategory.CLIPPING
    )
    assert GlitchCategory.from_str("Physics, Collision, and Spawn") == GlitchCategory.CLIPPING
    assert GlitchCategory.from_str("Animation and Pose Errors") == GlitchCategory.ANIMATION_POSE
    assert GlitchCategory.from_str("Rendering and Texture Issues") == GlitchCategory.TEXTURE
    assert (
        GlitchCategory.from_str("Camera, User Interface and Lighting Issues")
        == GlitchCategory.UI
    )


def test_benchmark_glitch_types():
    types = GlitchCategory.benchmark_glitch_types()
    assert len(types) == 4
    assert GlitchCategory.CLIPPING in types
    assert GlitchCategory.ANIMATION_POSE in types
    assert GlitchCategory.TEXTURE in types
    assert GlitchCategory.UI in types
