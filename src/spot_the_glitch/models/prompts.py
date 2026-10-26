"""Prompt engineering templates for Vision-Language Models (Zero-Shot, Few-Shot CoT, Reference-Based)."""

import json
import re
from typing import Any, Dict

ZERO_SHOT_SYSTEM_PROMPT = """You are an automated Visual Quality Assurance (QA) engineer inspecting video game screenshots.
Your objective is to detect visual glitches and graphics rendering bugs.

Evaluate whether the image contains any of the following 4 glitch types:
1. CLIPPING: Characters, weapons, or objects penetrating solid geometry/walls/floors, or floating unnaturally.
2. ANIMATION_POSE: Broken character rigging, T-pose, A-pose, inverted limbs, or broken ragdoll physics.
3. TEXTURE: Missing textures (bright magenta/purple or checkerboard patterns), severe UV stretching, or shadow flickering.
4. UI: Distorted, overlapping, or corrupted HUD elements, health bars, text strings, or missing icons.

Return ONLY a valid JSON object with these keys:
{
  "is_glitched": true or false,
  "confidence": 0.0 to 1.0,
  "glitch_type": "clipping" | "animation_pose" | "texture" | "ui" | "clean" | "other",
  "explanation": "Clear explanation of the glitch found or why the frame is normal"
}"""


FEW_SHOT_SYSTEM_PROMPT = """You are an automated Visual Quality Assurance (QA) engineer inspecting video game screenshots.
Analyze the visual scene step-by-step using Chain-of-Thought (CoT) reasoning before reaching a verdict.

Inspect:
- Geometry boundaries and character contact points (check for clipping)
- Character skeletal posture and joint rotations (check for T-pose/animation glitches)
- Surface materials, shaders, and textures (check for missing or checkerboard textures)
- HUD and interface layout (check for overlapping text or corrupted UI)

Return ONLY a valid JSON object:
{
  "reasoning": "Step-by-step visual audit of geometry, characters, textures, and UI",
  "is_glitched": true or false,
  "confidence": 0.0 to 1.0,
  "glitch_type": "clipping" | "animation_pose" | "texture" | "ui" | "clean" | "other",
  "explanation": "Summary conclusion"
}"""


REFERENCE_BASED_SYSTEM_PROMPT = """You are an automated Visual QA engineer evaluating video game stability.
You are given TWO images:
- Image 1: Reference Clean Frame (expected gameplay behavior)
- Image 2: Test Frame (under inspection)

Compare Image 2 against Image 1. Does Image 2 introduce an unexpected visual glitch (clipping, broken animation, missing texture, or broken UI) not present in the clean reference?

Return ONLY a valid JSON object:
{
  "is_glitched": true or false,
  "confidence": 0.0 to 1.0,
  "glitch_type": "clipping" | "animation_pose" | "texture" | "ui" | "clean" | "other",
  "discrepancy": "Detailed visual differences between reference and test frames",
  "explanation": "Final assessment"
}"""


def build_prompt(
    paradigm: str = "zero-shot",
    include_system_prompt: bool = True,
    has_reference: bool = False,
) -> str:
    """Return the prompt string matching the selected paradigm."""
    norm = paradigm.lower().replace("_", "-")
    if has_reference or "ref" in norm:
        return REFERENCE_BASED_SYSTEM_PROMPT
    if "few" in norm:
        return FEW_SHOT_SYSTEM_PROMPT
    return ZERO_SHOT_SYSTEM_PROMPT


def parse_vlm_json_response(raw_text: str) -> Dict[str, Any]:
    """Extract and parse a JSON object from raw or markdown-fenced VLM text output."""
    text = (raw_text or "").strip()
    if not text:
        return {}

    try:
        parsed = json.loads(text)
        if isinstance(parsed, dict):
            return parsed
    except json.JSONDecodeError:
        pass

    match = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", text, re.DOTALL)
    if match:
        try:
            parsed = json.loads(match.group(1))
            if isinstance(parsed, dict):
                return parsed
        except json.JSONDecodeError:
            pass

    match = re.search(r"(\{.*\})", text, re.DOTALL)
    if match:
        try:
            parsed = json.loads(match.group(1))
            if isinstance(parsed, dict):
                return parsed
        except json.JSONDecodeError:
            pass

    is_glitched = any(
        w in text.lower() for w in ["glitch", "bug", "defect", "broken", "clipping", "t-pose"]
    )
    return {
        "is_glitched": is_glitched,
        "confidence": 0.6,
        "glitch_type": "other" if is_glitched else "clean",
        "explanation": text[:250],
    }
