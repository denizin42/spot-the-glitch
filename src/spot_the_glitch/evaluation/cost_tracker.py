"""Cost tracking and pricing calculator for model inferences."""

from dataclasses import dataclass
from typing import Dict


@dataclass
class ModelPricing:
    """Pricing per 1M tokens (USD) and fixed cost per image."""

    model_name: str
    input_cost_per_million: float
    output_cost_per_million: float
    image_token_cost: float # Typical tokens per image

    def calculate_cost(self, prompt_tokens: int, completion_tokens: int) -> float:
        """Calculate total USD cost for a single query.

        TODO (Issue #3 - RQ2 Token Cost Economics):
            Compute and return total inference cost in USD:
            `input_cost = (prompt_tokens / 1_000_000.0) * self.input_cost_per_million`
            `output_cost = (completion_tokens / 1_000_000.0) * self.output_cost_per_million`
            Return `input_cost + output_cost`.
            (Verified by Mutant `MUT_09_COST_TRACKER_ZERO_BILLING` in `make mutation-test`.)
        """
        raise NotImplementedError("TODO (Issue #3): Implement ModelPricing.calculate_cost")


# Model Pricing Registry (USD, as of standard pricing schedules)
PRICING_TABLE: Dict[str, ModelPricing] = {
    # CLIP Linear Probe: local inference compute (electricity/GPU amortization estimate)
    "clip": ModelPricing("clip-baseline", 0.0, 0.0, 0.000005),
    "clip-linear-probe": ModelPricing("clip-linear-probe", 0.0, 0.0, 0.000005),

    # Google Gemini Models
    "gemini-2.5-flash": ModelPricing("gemini-2.5-flash", 0.075, 0.30, 258),
    "gemini-1.5-flash": ModelPricing("gemini-1.5-flash", 0.075, 0.30, 258),
    "gemini-1.5-pro": ModelPricing("gemini-1.5-pro", 1.25, 5.00, 258),

    # OpenAI Models
    "gpt-4o-mini": ModelPricing("gpt-4o-mini", 0.15, 0.60, 2833),
    "gpt-4o": ModelPricing("gpt-4o", 2.50, 10.00, 2833),

    # Anthropic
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
        self.pricing = PRICING_TABLE.get(model_name.lower(), PRICING_TABLE["gemini-2.5-flash"])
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

        cost = self.pricing.calculate_cost(prompt_tokens, completion_tokens)
        self.total_cost_usd += cost
        return cost

    def get_summary(self) -> Dict[str, float]:
        """Return average cost per image and total expenditure.

        TODO (Issue #3 - RQ2 Cost Summary):
            Compute `avg_cost = self.total_cost_usd / self.total_images` (or `0.0` if `total_images == 0`)
            and return a dictionary with keys:
            - `"total_images"`
            - `"total_prompt_tokens"`
            - `"total_completion_tokens"`
            - `"total_cost_usd"` (rounded to 6 decimals)
            - `"cost_per_image_usd"` (rounded to 6 decimals)
        """
        raise NotImplementedError("TODO (Issue #3): Implement CostTracker.get_summary")
