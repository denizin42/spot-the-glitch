"""Tests for VLM prompt templates."""

from spot_the_glitch.models.prompts import (
    build_prompt,
)


def test_build_prompt_zero_shot():
    prompt = build_prompt("zero-shot")
    assert "CLIPPING" in prompt
    assert "ANIMATION_POSE" in prompt
    assert "TEXTURE" in prompt
    assert "UI" in prompt
    assert "is_glitched" in prompt


def test_build_prompt_few_shot():
    prompt = build_prompt("few-shot")
    assert "Chain-of-Thought" in prompt or "reasoning" in prompt


def test_build_prompt_reference():
    prompt = build_prompt(has_reference=True)
    assert "Reference Clean Frame" in prompt or "Image 1" in prompt
