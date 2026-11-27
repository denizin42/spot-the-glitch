"""Tests for VLM prompt templates."""

from spot_the_glitch.models.prompts import (
    CLAUDE_CONSERVATIVE_SYSTEM_PROMPT,
    CLAUDE_FEW_SHOT_SYSTEM_PROMPT,
    build_prompt,
    parse_vlm_json_response,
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


def test_build_prompt_conservative():
    prompt = build_prompt("conservative")
    assert "false positive" in prompt.lower() or "false-positive" in prompt.lower()
    assert "is_glitched" in prompt
    assert "confidence" in prompt


def test_parse_vlm_json_response_empty_and_none():
    assert parse_vlm_json_response("") == {}
    assert parse_vlm_json_response("   \n\t ") == {}
    assert parse_vlm_json_response(None) == {}  # type: ignore[arg-type]


def test_parse_vlm_json_response_raw_json():
    raw = '{"is_glitched": false, "confidence": 0.92, "glitch_type": "clean"}'
    parsed = parse_vlm_json_response(raw)
    assert parsed["is_glitched"] is False
    assert parsed["confidence"] == 0.92
    assert parsed["glitch_type"] == "clean"


def test_parse_vlm_json_response_embedded_in_prose():
    raw = (
        "Looking closely at the gameplay frame:\n"
        '{"is_glitched": true, "confidence": 0.88, "glitch_type": "clipping"}\n'
        "Let me know if you need more details."
    )
    parsed = parse_vlm_json_response(raw)
    assert parsed["is_glitched"] is True
    assert parsed["glitch_type"] == "clipping"


def test_parse_vlm_json_response_keyword_fallback():
    glitch_parsed = parse_vlm_json_response("There is severe clipping and a t-pose bug here.")
    assert glitch_parsed["is_glitched"] is True

    clean_parsed = parse_vlm_json_response("Everything looks clean with no glitch visible.")
    assert clean_parsed["is_glitched"] is False


def test_claude_prompts_do_not_request_chain_of_thought():
    """Claude refuses prompts asking for its chain-of-thought; its variants must avoid that."""
    for claude_prompt in (CLAUDE_FEW_SHOT_SYSTEM_PROMPT, CLAUDE_CONSERVATIVE_SYSTEM_PROMPT):
        assert "Chain-of-Thought" not in claude_prompt
        assert '"reasoning"' not in claude_prompt
        assert "is_glitched" in claude_prompt
