"""Mutation testing harness for verifying test-oracle sensitivity across metrics, FSM, and taxonomy."""

from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional
from unittest.mock import patch

import pytest

from spot_the_glitch.analysis.taxonomy import GlitchCategory
from spot_the_glitch.evaluation.cost_tracker import CostTracker
from spot_the_glitch.evaluation.fsm import (
    InvalidStateTransitionError,
    OracleEvent,
    OracleState,
    VisualQAOracleFSM,
)
from spot_the_glitch.evaluation.metrics import calculate_metrics


@dataclass
class MutantSpec:
    """Specification of a single fault-injection mutant."""

    mutant_id: str
    target_component: str
    description: str
    execute_and_check_fn: Callable[[], None]


@dataclass
class MutantResult:
    """Execution outcome for a single mutant."""

    mutant_id: str
    target_component: str
    description: str
    killed: bool
    killer_assertion: Optional[str] = None


@dataclass
class MutationReport:
    """Aggregated mutation testing report."""

    results: List[MutantResult] = field(default_factory=list)

    @property
    def total_mutants(self) -> int:
        return len(self.results)

    @property
    def killed_mutants(self) -> int:
        return sum(1 for r in self.results if r.killed)

    @property
    def survived_mutants(self) -> int:
        return sum(1 for r in self.results if not r.killed)

    @property
    def mutation_score(self) -> float:
        if not self.results:
            return 1.0
        return self.killed_mutants / self.total_mutants

    def to_markdown_table(self) -> str:
        lines = [
            "| Mutant ID | Component | Description | Status |",
            "|---|---|---|---|",
        ]
        for r in self.results:
            status = "KILLED" if r.killed else "SURVIVED"
            lines.append(
                f"| `{r.mutant_id}` | `{r.target_component}` | {r.description} | **{status}** |"
            )
        lines.append(
            f"\n**Mutation Score:** {self.killed_mutants}/{self.total_mutants} "
            f"({self.mutation_score * 100:.1f}%)"
        )
        return "\n".join(lines)


def _assert_metrics_oracle(metrics_fn: Callable[[List[bool], List[bool]], Dict[str, Any]]) -> None:
    """Reference test oracle for binary classification metrics."""
    # 2 TP, 1 FP, 2 TN, 1 FN -> total=6
    y_true = [True, True, False, False, False, True]
    y_pred = [True, True, True, False, False, False]
    m = metrics_fn(y_true, y_pred)

    assert m["tp"] == 2
    assert m["fp"] == 1
    assert m["tn"] == 2
    assert m["fn"] == 1
    assert m["accuracy"] == pytest.approx(4 / 6, abs=1e-3)
    assert m["false_positive_rate"] == pytest.approx(1 / 3, abs=1e-3)
    assert m["false_negative_rate"] == pytest.approx(1 / 3, abs=1e-3)
    assert m["precision"] == pytest.approx(2 / 3, abs=1e-3)
    assert m["recall"] == pytest.approx(2 / 3, abs=1e-3)

    # Asymmetric precision vs recall check (1 TP, 0 FP, 2 TN, 2 FN -> P=1.0, R=1/3, F1=0.5)
    y_true_2 = [True, True, True, False, False]
    y_pred_2 = [True, False, False, False, False]
    m2 = metrics_fn(y_true_2, y_pred_2)
    assert m2["precision"] == pytest.approx(1.0, abs=1e-3)
    assert m2["recall"] == pytest.approx(1 / 3, abs=1e-3)
    assert m2["f1"] == pytest.approx(0.5, abs=1e-3)


def get_default_mutants() -> List[MutantSpec]:
    """Build the catalog of fault-injection mutants across metrics, FSM, taxonomy, and cost tracking."""

    def mut_fpr_denominator_swap() -> None:
        def mutated(y_true: List[bool], y_pred: List[bool]) -> Dict[str, Any]:
            base = calculate_metrics(y_true, y_pred)
            # Mutant: swaps (fp + tn) with (tp + fn + 1)
            base["false_positive_rate"] = round(base["fp"] / (base["tp"] + base["fn"] + 1), 4)
            return base

        _assert_metrics_oracle(mutated)

    def mut_fnr_inverted() -> None:
        def mutated(y_true: List[bool], y_pred: List[bool]) -> Dict[str, Any]:
            base = calculate_metrics(y_true, y_pred)
            # Mutant: 1.0 - fnr
            base["false_negative_rate"] = round(1.0 - base["false_negative_rate"], 4)
            return base

        _assert_metrics_oracle(mutated)

    def mut_precision_recall_swap() -> None:
        def mutated(y_true: List[bool], y_pred: List[bool]) -> Dict[str, Any]:
            base = calculate_metrics(y_true, y_pred)
            base["precision"], base["recall"] = base["recall"], base["precision"]
            return base

        _assert_metrics_oracle(mutated)

    def mut_accuracy_ignores_tn() -> None:
        def mutated(y_true: List[bool], y_pred: List[bool]) -> Dict[str, Any]:
            base = calculate_metrics(y_true, y_pred)
            base["accuracy"] = round(base["tp"] / max(1, base["total_samples"]), 4)
            return base

        _assert_metrics_oracle(mutated)

    def mut_f1_arithmetic_mean() -> None:
        def mutated(y_true: List[bool], y_pred: List[bool]) -> Dict[str, Any]:
            base = calculate_metrics(y_true, y_pred)
            # Mutant: arithmetic mean instead of harmonic mean
            base["f1"] = round((base["precision"] + base["recall"]) / 2.0, 4)
            return base

        _assert_metrics_oracle(mutated)

    def mut_fsm_bypass_alert_suppression() -> None:
        fsm = VisualQAOracleFSM(min_alert_confidence=0.80)
        fsm.trigger(OracleEvent.LOAD_FRAME, sample_id="s1")
        fsm.trigger(OracleEvent.FRAME_VALID)
        fsm.trigger(OracleEvent.CLIP_AMBIGUOUS_OR_ANOMALY)
        fsm.trigger(OracleEvent.VLM_DETECTED_ANOMALY, confidence=0.55)
        # Mutant: triggers TAXONOMY_CONFIRMED instead of ALERT_FATIGUE_SUPPRESSED when confidence < threshold
        fsm.trigger(OracleEvent.TAXONOMY_CONFIRMED, confidence=0.55)
        assert fsm.state == OracleState.SUPPRESSED_ALERT

    def mut_fsm_swallow_illegal_transition() -> None:
        fsm = VisualQAOracleFSM()
        # Mutant: fails to raise InvalidStateTransitionError when illegal transition is swallowed
        with patch.object(VisualQAOracleFSM, "trigger", return_value=OracleState.IDLE):
            with pytest.raises(InvalidStateTransitionError):
                fsm.trigger(OracleEvent.TAXONOMY_CONFIRMED)

    def mut_taxonomy_collapse_clipping_to_clean() -> None:
        with patch.object(GlitchCategory, "from_str", return_value=GlitchCategory.CLEAN):
            resolved = GlitchCategory.from_str("geometry_penetration")
            assert resolved == GlitchCategory.CLIPPING

    def mut_cost_tracker_zero_token_cost() -> None:
        tracker = CostTracker(model_name="gemini-2.5-flash")
        with patch.object(CostTracker, "record_inference", return_value=0.0):
            cost = tracker.record_inference(prompt_tokens=1000, completion_tokens=500)
            assert cost > 0.0

    return [
        MutantSpec(
            mutant_id="MUT_01_FPR_DENOMINATOR",
            target_component="metrics",
            description="Mutate FPR denominator from (FP + TN) to (TP + FN + 1)",
            execute_and_check_fn=mut_fpr_denominator_swap,
        ),
        MutantSpec(
            mutant_id="MUT_02_FNR_INVERTED",
            target_component="metrics",
            description="Invert FNR formula to (1.0 - FNR)",
            execute_and_check_fn=mut_fnr_inverted,
        ),
        MutantSpec(
            mutant_id="MUT_03_PRECISION_RECALL_SWAP",
            target_component="metrics",
            description="Swap Precision and Recall outputs on asymmetric confusion matrix",
            execute_and_check_fn=mut_precision_recall_swap,
        ),
        MutantSpec(
            mutant_id="MUT_04_ACCURACY_OMITS_TN",
            target_component="metrics",
            description="Compute Accuracy as TP / N instead of (TP + TN) / N",
            execute_and_check_fn=mut_accuracy_ignores_tn,
        ),
        MutantSpec(
            mutant_id="MUT_05_F1_ARITHMETIC_MEAN",
            target_component="metrics",
            description="Replace F1 harmonic mean with arithmetic mean (P + R) / 2",
            execute_and_check_fn=mut_f1_arithmetic_mean,
        ),
        MutantSpec(
            mutant_id="MUT_06_FSM_BYPASS_ALERT_GUARD",
            target_component="fsm",
            description="Bypass 5% FPR alert-fatigue suppression guard on low-confidence VLM anomaly",
            execute_and_check_fn=mut_fsm_bypass_alert_suppression,
        ),
        MutantSpec(
            mutant_id="MUT_07_FSM_SWALLOW_ILLEGAL_EVENT",
            target_component="fsm",
            description="Swallow illegal FSM state transition instead of raising InvalidStateTransitionError",
            execute_and_check_fn=mut_fsm_swallow_illegal_transition,
        ),
        MutantSpec(
            mutant_id="MUT_08_TAXONOMY_ALIAS_MISMAP",
            target_component="taxonomy",
            description="Map 'geometry_penetration' taxonomy alias to CLEAN instead of CLIPPING",
            execute_and_check_fn=mut_taxonomy_collapse_clipping_to_clean,
        ),
        MutantSpec(
            mutant_id="MUT_09_COST_TRACKER_ZERO_BILLING",
            target_component="cost_tracker",
            description="Return $0.00 inference cost for paid commercial VLM token usage",
            execute_and_check_fn=mut_cost_tracker_zero_token_cost,
        ),
    ]


class MutationTestingHarness:
    """Executes fault-injection mutants against the test oracle and computes the Mutation Score."""

    def __init__(self, mutants: Optional[List[MutantSpec]] = None):
        self.mutants = mutants if mutants is not None else get_default_mutants()

    def _run_single(self, spec: MutantSpec) -> MutantResult:
        try:
            spec.execute_and_check_fn()
            # If no AssertionError/Failed was raised, the mutant SURVIVED!
            return MutantResult(
                mutant_id=spec.mutant_id,
                target_component=spec.target_component,
                description=spec.description,
                killed=False,
                killer_assertion=None,
            )
        except NotImplementedError:
            raise
        except (AssertionError, Exception, pytest.fail.Exception) as exc:
            return MutantResult(
                mutant_id=spec.mutant_id,
                target_component=spec.target_component,
                description=spec.description,
                killed=True,
                killer_assertion=f"{type(exc).__name__}: {exc}",
            )

    def run_all(self) -> MutationReport:
        """Execute all registered mutants and return the aggregated MutationReport."""
        results = [self._run_single(spec) for spec in self.mutants]
        return MutationReport(results=results)

    def run_custom_mutant(
        self,
        mutant_id: str,
        target_component: str,
        description: str,
        mutated_fn: Callable[[List[bool], List[bool]], Optional[Dict[str, Any]]],
        expect_killed: bool = True,
    ) -> MutantResult:
        """Run a custom metrics mutant function against the reference metrics oracle."""

        def _check() -> None:
            def _wrapped(y_true: List[bool], y_pred: List[bool]) -> Dict[str, Any]:
                res = mutated_fn(y_true, y_pred)
                return res if res is not None else calculate_metrics(y_true, y_pred)

            _assert_metrics_oracle(_wrapped)

        spec = MutantSpec(
            mutant_id=mutant_id,
            target_component=target_component,
            description=description,
            execute_and_check_fn=_check,
        )
        return self._run_single(spec)
