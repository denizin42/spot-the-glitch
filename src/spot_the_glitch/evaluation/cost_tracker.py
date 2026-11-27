"""Cost tracking and pricing calculator for model inferences."""

from dataclasses import dataclass
from typing import Dict


@dataclass
class ModelPricing:
    """Pricing per 1M tokens (USD) and fixed cost per image."""

    model_name: str
    input_cost_per_million: float
    output_cost_per_million: float
    image_token_cost: float  # Typical tokens per image

    def calculate_cost(
        self, prompt_tokens: int, completion_tokens: int, image_count: int = 1
    ) -> float:
        """Calculate total USD cost for a single query or local image batch."""
        if self.input_cost_per_million > 0 or self.output_cost_per_million > 0:
            return ((prompt_tokens / 1000000) * self.input_cost_per_million) + (
                (completion_tokens / 1000000) * self.output_cost_per_million
            )
        if self.image_token_cost > 0:
            return image_count * self.image_token_cost
        return 0.0


# Model Pricing Registry (USD, as of standard pricing schedules)
PRICING_TABLE: Dict[str, ModelPricing] = {
    # CLIP Linear Probe: local inference compute (electricity/GPU amortization estimate)
    "clip": ModelPricing("clip-baseline", 0.0, 0.0, 0.000005),
    "clip-linear-probe": ModelPricing("clip-linear-probe", 0.0, 0.0, 0.000005),
    # Google Gemini Models
    "gemini-4-carbon": ModelPricing("gemini-4-carbon", 2.00, 10.00, 1100),
    "gemini-4-neon": ModelPricing("gemini-4-neon", 3.00, 15.00, 1100),
    "gemini-4-hydrogen": ModelPricing("gemini-4-hydrogen", 1.50, 7.50, 1100),
    "gemini-3.8-flash": ModelPricing("gemini-3.8-flash", 0.75, 3.75, 1100),
    "gemini-3.5-flash-lite": ModelPricing("gemini-3.5-flash-lite", 0.30, 2.50, 1100),
    "gemini-3.1-flash-lite": ModelPricing("gemini-3.1-flash-lite", 0.25, 1.50, 1100),
    "gemini-2.5-flash-lite": ModelPricing("gemini-2.5-flash-lite", 0.10, 0.40, 258),
    "gemini-2.5-flash": ModelPricing("gemini-2.5-flash", 0.30, 2.50, 258),
    "gemini-1.5-flash": ModelPricing("gemini-1.5-flash", 0.075, 0.30, 258),
    "gemini-1.5-pro": ModelPricing("gemini-1.5-pro", 1.25, 5.00, 258),
    # OpenAI Models
    "gpt-6-luna": ModelPricing("gpt-6-luna", 0.10, 0.50, 1100),
    "gpt-5-mini": ModelPricing("gpt-5-mini", 0.25, 2.00, 1100),
    "gpt-4.1-mini": ModelPricing("gpt-4.1-mini", 0.40, 1.60, 1100),
    "gpt-4o-mini": ModelPricing("gpt-4o-mini", 0.15, 0.60, 2833),
    "gpt-4o": ModelPricing("gpt-4o", 2.50, 10.00, 2833),
    # Anthropic (Claude Platform list prices, prompts up to 100K tokens)
    "claude-sonnet-5-5": ModelPricing("claude-sonnet-5-5", 2.00, 10.00, 1600),
    "claude-haiku-5-5": ModelPricing("claude-haiku-5-5", 0.10, 0.50, 1600),
    "claude-3-5-sonnet": ModelPricing("claude-3-5-sonnet", 3.00, 15.00, 1600),
    "claude-3-5-sonnet-latest": ModelPricing("claude-3-5-sonnet-latest", 3.00, 15.00, 1600),
    "claude-3-7-sonnet": ModelPricing("claude-3-7-sonnet", 3.00, 15.00, 1600),
    "claude-3-5-haiku": ModelPricing("claude-3-5-haiku", 0.80, 4.00, 1600),
    # Open Source (self-hosted / zero API cost)
    "qwen2-vl": ModelPricing("qwen2-vl", 0.0, 0.0, 0.00002),
    "mock-vlm": ModelPricing("mock-vlm", 0.0, 0.0, 0.0),
}


class CostTracker:
    """Tracks token expenditures and costs across benchmark runs."""

    def __init__(self, model_name: str = "gemini-2.5-flash"):
        self.model_name = model_name
        lower_name = model_name.lower()
        pricing = PRICING_TABLE.get(lower_name)
        if pricing is None:
            for key in sorted(PRICING_TABLE, key=len, reverse=True):
                if lower_name.startswith(key):
                    pricing = PRICING_TABLE[key]
                    break
        self.pricing = pricing or PRICING_TABLE["gemini-2.5-flash"]
        self.total_prompt_tokens = 0
        self.total_completion_tokens = 0
        self.total_images = 0
        self.total_cost_usd = 0.0

    def reset(self) -> None:
        """Reset accumulated token, image, and cost counters."""
        self.total_prompt_tokens = 0
        self.total_completion_tokens = 0
        self.total_images = 0
        self.total_cost_usd = 0.0

    def record_inference(
        self,
        prompt_tokens: int = 300,
        completion_tokens: int = 100,
        image_count: int = 1,
    ) -> float:
        """Record an inference event and return its dollar cost."""
        self.total_prompt_tokens += prompt_tokens
        self.total_completion_tokens += completion_tokens
        self.total_images += image_count

        cost = self.pricing.calculate_cost(
            prompt_tokens, completion_tokens, image_count=image_count
        )
        self.total_cost_usd += cost
        return cost

    def get_summary(self) -> Dict[str, float]:
        """Return average cost per image and total expenditure.
        """
        average_cost_per_image = 0.0
        if self.total_images > 0:
            average_cost_per_image = self.total_cost_usd / self.total_images

        return {"total_images": self.total_images,
                "total_prompt_tokens": self.total_prompt_tokens,
                "total_completion_tokens": self.total_completion_tokens,
                "total_cost_usd": round(self.total_cost_usd, 6),
                "cost_per_image_usd": round(average_cost_per_image, 6)}
