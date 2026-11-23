"""Prompt engineering templates for Vision-Language Models (Zero-Shot, Few-Shot CoT, Reference-Based)."""

from typing import Any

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


def build_prompt(
    paradigm: str = "zero-shot",
    include_system_prompt: bool = True,
    has_reference: bool = False,
) -> str:
    """Return the prompt string matching the selected paradigm.
    """
    norm = paradigm.lower().replace("_", "-")
    if has_reference is True or "ref" in norm:
        return REFERENCE_BASED_SYSTEM_PROMPT
    elif "few" in norm:
        return FEW_SHOT_SYSTEM_PROMPT
    else:
        return ZERO_SHOT_SYSTEM_PROMPT

def parse_vlm_json_response(raw_text: str) -> dict[str, Any]:
    """Extract and parse a JSON object from raw or markdown-fenced VLM text output.

    TODO (Issues #3 & #4 - VLM Response JSON Parser):
        Requirements:
        - Return `{}` for empty, whitespace-only, or `None` input.
        - Support plain JSON, JSON wrapped in Markdown code fences, and JSON
          embedded inside surrounding prose.
        - If no valid JSON object can be extracted, fall back to a simple
          keyword heuristic for common glitch terms or return `{}`.
    """
    if raw_text == "":
        return {}
    raise NotImplementedError(
        "TODO (Issues #3 & #4): Implement parse_vlm_json_response in prompts.py"
    )
