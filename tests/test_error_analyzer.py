"""TDD unit tests for Issue #5 ErrorAnalyzer taxonomy breakdown."""

from pathlib import Path

import pytest

from spot_the_glitch.analysis.error_analyzer import ErrorAnalyzer, FailureReport
from spot_the_glitch.analysis.taxonomy import GlitchCategory
from spot_the_glitch.datasets.base import GlitchSample


def _make_sample(sample_id: str, is_glitched: bool, category: GlitchCategory) -> GlitchSample:
    return GlitchSample(
        sample_id=sample_id,
        image_path=Path(f"{sample_id}.png"),
        is_glitched=is_glitched,
        glitch_type=category,
    )


def test_error_analyzer_mismatched_lengths_raises():
    analyzer = ErrorAnalyzer()
    samples = [_make_sample("s1", True, GlitchCategory.CLIPPING)]
    with pytest.raises(ValueError):
        analyzer.analyze(samples, [])


def test_error_analyzer_empty_and_zero_division_guard():
    analyzer = ErrorAnalyzer()
    report = analyzer.analyze([], [])
    assert isinstance(report, FailureReport)
    for cat in GlitchCategory.benchmark_glitch_types():
        stats = report.category_stats[cat.value]
        assert stats["total"] == 0
        assert stats["detected"] == 0
        assert stats["missed"] == 0
        assert stats["recall"] == 0.0


def test_error_analyzer_per_category_recall_and_fp_fn():
    analyzer = ErrorAnalyzer()
    samples = [
        _make_sample("c1", True, GlitchCategory.CLIPPING),
        _make_sample("c2", True, GlitchCategory.CLIPPING),
        _make_sample("t1", True, GlitchCategory.TEXTURE),
        _make_sample("ok1", False, GlitchCategory.CLEAN),
        _make_sample("ok2", False, GlitchCategory.CLEAN),
    ]
    predictions = [
        {"is_glitched": True, "glitch_type": "clipping"},
        {"is_glitched": False, "glitch_type": "clean"},
        {"is_glitched": True, "glitch_type": "texture"},
        {"is_glitched": True, "glitch_type": "ui"},
        {"is_glitched": False, "glitch_type": "clean"},
    ]

    report = analyzer.analyze(samples, predictions)

    clip_stats = report.category_stats[GlitchCategory.CLIPPING.value]
    assert clip_stats["total"] == 2
    assert clip_stats["detected"] == 1
    assert clip_stats["missed"] == 1
    assert clip_stats["recall"] == pytest.approx(0.5)

    tex_stats = report.category_stats[GlitchCategory.TEXTURE.value]
    assert tex_stats["total"] == 1
    assert tex_stats["detected"] == 1
    assert tex_stats["missed"] == 0
    assert tex_stats["recall"] == pytest.approx(1.0)

    ui_stats = report.category_stats[GlitchCategory.UI.value]
    assert ui_stats["total"] == 0
    assert ui_stats["recall"] == 0.0

    assert len(report.false_negative_samples) == 1
    assert len(report.false_positive_samples) == 1


def test_failure_report_to_dataframe_and_markdown_table(monkeypatch):
    import pandas as pd

    analyzer = ErrorAnalyzer()
    samples = [
        _make_sample("c1", True, GlitchCategory.CLIPPING),
        _make_sample("t1", True, GlitchCategory.TEXTURE),
    ]
    preds = [
        {"is_glitched": True, "glitch_type": "clipping"},
        {"is_glitched": False, "glitch_type": "clean"},
    ]
    report = analyzer.analyze(samples, preds)

    df = report.to_dataframe()
    assert list(df.columns) == [
        "Category",
        "Total Ground Truth",
        "Detected (TP)",
        "Missed (FN)",
        "Recall (%)",
    ]
    assert len(df) == 4

    md = report.to_markdown_table()
    assert "Clipping / Geometry Penetration" in md

    # Exercise pure-Python fallback path when tabulate / to_markdown is unavailable
    def _raise_import_error(*_args, **_kwargs):
        raise ImportError("tabulate not installed")

    monkeypatch.setattr(pd.DataFrame, "to_markdown", _raise_import_error)
    fallback_md = report.to_markdown_table()
    assert "| Category | Total Ground Truth |" in fallback_md
    assert "100.0%" in fallback_md
