"""Prompt engineering templates for Vision-Language Models (Zero-Shot, Few-Shot CoT, Reference-Based)."""

from typing import Any, Dict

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

    TODO (Issues #3 & #4 - Prompt Selection Logic):
        1. Normalize `paradigm` (e.g., `paradigm.lower().replace("_", "-")`).
        2. If `has_reference` is True or `"ref"` is in `norm`, return `REFERENCE_BASED_SYSTEM_PROMPT`.
        3. If `"few"` is in `norm`, return `FEW_SHOT_SYSTEM_PROMPT`.
        4. Otherwise, return `ZERO_SHOT_SYSTEM_PROMPT`.
    """
    raise NotImplementedError("TODO (Issues #3 & #4): Implement build_prompt in prompts.py")


def parse_vlm_json_response(raw_text: str) -> Dict[str, Any]:
    """Extract and parse a JSON object from raw or markdown-fenced VLM text output.

    TODO (Issues #3 & #4 - VLM Response JSON Parser):
        1. Handle empty/None `raw_text` by returning `{}`.
        2. Try `json.loads(text)` directly if the VLM returned raw JSON.
        3. If wrapped in Markdown code fences (e.g. ```json { ... } ```), extract the JSON block
           via regex (`re.search(r"```(?:json)?\\s*(\\{.*?\\})\\s*```", text, re.DOTALL)`) and parse it.
        4. Fallback: search for any `{...}` object or keyword heuristic (`"glitch"`, `"clipping"`, `"t-pose"`).
    """
    raise NotImplementedError(
        "TODO (Issues #3 & #4): Implement parse_vlm_json_response in prompts.py"
    )
