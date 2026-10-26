"""Visualizers and paper table generators for UISE 2027."""

from typing import Any, Dict, List


def generate_uise_latex_table(benchmark_results: List[Dict[str, Any]]) -> str:
    r"""Generate LaTeX table code for UISE 2027 paper submission comparing models and baselines.

    Columns: Model | Type | Acc (%) | FPR (%) | F1 | Cost / 1k Img ($)
    """
    lines = [
        r"\begin{table}[t]",
        r"\centering",
        r"\caption{Glitch Detection Benchmark: Vision-Language Models vs. Lightweight CLIP Baseline}",
        r"\label{tab:glitch_benchmark}",
        r"\begin{tabular}{lccccc}",
        r"\toprule",
        r"\textbf{Model / Baseline} & \textbf{Paradigm} & \textbf{Acc (\%)} & \textbf{FPR (\%)} & \textbf{F1} & \textbf{Cost / 1k (\$)} \\",
        r"\midrule",
    ]

    for res in benchmark_results:
        name = res.get("model", "Unknown")
        paradigm = res.get("paradigm", "Zero-Shot")
        acc = f"{res.get('accuracy', 0.0) * 100:.1f}"
        fpr = f"{res.get('false_positive_rate', 0.0) * 100:.1f}"
        f1 = f"{res.get('f1', 0.0):.2f}"
        cost_1k = f"{res.get('cost_per_image_usd', 0.0) * 1000.0:.4f}"
        lines.append(f"{name} & {paradigm} & {acc} & {fpr} & {f1} & \\${cost_1k} \\\\")

    lines.extend([
        r"\bottomrule",
        r"\end{tabular}",
        r"\end{table}",
    ])
    return "\n".join(lines)


def print_ascii_summary(title: str, metrics: Dict[str, Any]) -> None:
    """Print clean terminal summary box."""
    print("=" * 60)
    print(f"  {title.upper()}")
    print("=" * 60)
    for k, v in metrics.items():
        if isinstance(v, float):
            print(f"  {k:<28}: {v:10.4f}")
        else:
            print(f"  {k:<28}: {v}")
    print("=" * 60)
