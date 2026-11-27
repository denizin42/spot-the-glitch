"""Prompt engineering templates for Vision-Language Models (Zero-Shot, Few-Shot CoT, Reference-Based)."""

import json
from typing import Any, Dict, Optional

# TODO (Issues #3 & #4 - VLM Prompt Engineering):
# Refine these 3 system prompts and implement `build_prompt` and `parse_vlm_json_response` below.
ZERO_SHOT_SYSTEM_PROMPT = """You are an automated Visual Quality Assurance (QA) engineer inspecting video game screenshots.
Evaluate whether the image contains CLIPPING, ANIMATION_POSE, TEXTURE, or UI glitches.
Return ONLY a valid JSON object with keys: "is_glitched", "confidence", "glitch_type", "explanation"."""

FEW_SHOT_SYSTEM_PROMPT = """You are an automated Visual Quality Assurance (QA) engineer inspecting video game screenshots.
Analyze the visual scene step-by-step using Chain-of-Thought (CoT) reasoning before reaching a verdict.
Return ONLY a valid JSON object with keys: "reasoning", "is_glitched", "confidence", "glitch_type", "explanation"."""

REFERENCE_BASED_SYSTEM_PROMPT = """You are an automated Visual QA engineer evaluating video game stability.
Compare Image 2 (Test Frame) against Image 1 (Reference Clean Frame) to detect unexpected visual glitches.
Return ONLY a valid JSON object with keys: "is_glitched", "confidence", "glitch_type", "discrepancy", "explanation"."""

CONSERVATIVE_SYSTEM_PROMPT = """You are a strict, low-false-positive Visual Quality Assurance (QA) engineer inspecting video game screenshots (target false positive rate < 5%).
Default to "is_glitched": false unless there is unmistakable, objective visual evidence of a real game bug (CLIPPING, ANIMATION_POSE, TEXTURE, or UI defect).
Do NOT flag intentional art styles, low-poly models, dark lighting, shadows, motion blur, compression artifacts, normal HUD overlays, or unusual camera angles as glitches.
Calibrate "confidence" honestly between 0.0 and 1.0 (reserve >= 0.90 only for unmistakable defects).
Return ONLY a valid JSON object with keys: "reasoning", "is_glitched", "confidence", "glitch_type", "explanation"."""


# Claude-only variants: same task, but without asking the model to output its
# chain-of-thought (Claude refuses those requests). Documented deviation for the paper.
CLAUDE_FEW_SHOT_SYSTEM_PROMPT = """You are an automated Visual Quality Assurance (QA) engineer inspecting video game screenshots.
Briefly list what you observe in the scene, then decide whether it contains CLIPPING, ANIMATION_POSE, TEXTURE, or UI glitches.
Return ONLY a valid JSON object with keys: "observations", "is_glitched", "confidence", "glitch_type", "explanation"."""

CLAUDE_CONSERVATIVE_SYSTEM_PROMPT = CONSERVATIVE_SYSTEM_PROMPT.replace('"reasoning"', '"observations"')

def build_prompt(
    paradigm: str = "zero-shot",
    include_system_prompt: bool = True,
    has_reference: bool = False,
) -> str:
    """Return the prompt string matching the selected paradigm."""
    norm = paradigm.lower().replace("_", "-")
    if "conservative" in norm or "precision" in norm:
        return CONSERVATIVE_SYSTEM_PROMPT
    if has_reference is True or "ref" in norm:
        return REFERENCE_BASED_SYSTEM_PROMPT
    if "few" in norm:
        return FEW_SHOT_SYSTEM_PROMPT
    return ZERO_SHOT_SYSTEM_PROMPT


def parse_vlm_json_response(raw_text: Optional[str]) -> Dict[str, Any]:
    """Extract and parse a JSON object from raw or markdown-fenced VLM text output."""
    if not raw_text or not raw_text.strip():
        return {}

    stripped = raw_text.strip()
    try:
        json_response = json.loads(stripped)
        if isinstance(json_response, dict):
            return json_response
    except json.JSONDecodeError:
        pass

    start = raw_text.find("{")
    end = raw_text.rfind("}")
    if start != -1 and end != -1 and end > start:
        try:
            embedded = json.loads(raw_text[start : end + 1])
            if isinstance(embedded, dict):
                return embedded
        except json.JSONDecodeError:
            pass

    lowered = raw_text.casefold()
    no_glitch_words = ("no glitch", "not glitched", "clean", "no bug")
    if any(word in lowered for word in no_glitch_words):
        return {"is_glitched": False}

    glitch_words = (
        "glitch",
        "clipping",
        "t-pose",
        "bug",
        "artifact",
        "distortion",
        "texture",
        "floating",
    )
    if any(word in lowered for word in glitch_words):
        return {"is_glitched": True}

    return {}
