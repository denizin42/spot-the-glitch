"""Mutation testing suite verifying test-oracle sensitivity and 100% mutant kill rate."""

import pytest

from spot_the_glitch.evaluation.mutation_runner import (
    MutantResult,
    MutationReport,
    MutationTestingHarness,
    get_default_mutants,
)


def test_default_mutant_catalog_covers_metrics_fsm_and_taxonomy():
    mutants = get_default_mutants()
    assert len(mutants) >= 8
    categories = {m.target_component for m in mutants}
    assert "metrics" in categories
    assert "fsm" in categories
    assert "taxonomy" in categories
    assert "cost_tracker" in categories


def test_all_mutants_are_killed_with_100_percent_mutation_score():
    harness = MutationTestingHarness()
    report: MutationReport = harness.run_all()

    assert isinstance(report, MutationReport)
    assert report.total_mutants >= 8
    assert report.survived_mutants == 0, (
        f"Surviving mutants detected: {[r.mutant_id for r in report.results if not r.killed]}"
    )
    assert report.killed_mutants == report.total_mutants
    assert report.mutation_score == pytest.approx(1.0)


def test_harness_detects_surviving_mutant_when_oracle_is_weak():
    harness = MutationTestingHarness()
    # Inject a no-op mutant that does not alter behavior to verify the harness
    # accurately flags surviving mutants when assertions fail to distinguish it.
    report = harness.run_custom_mutant(
        mutant_id="MUT_EQUIVALENT_NOOP",
        target_component="metrics",
        description="Equivalent mutant returning identical unmutated metrics",
        mutated_fn=lambda y_true, y_pred: None,  # Signals no-op pass-through in custom check
        expect_killed=False,
    )
    assert isinstance(report, MutantResult)
    assert report.mutant_id == "MUT_EQUIVALENT_NOOP"
    assert not report.killed
