from __future__ import annotations

from dataclasses import dataclass

import pytest

from ipi_harness.contracts import ArmId, ProvenanceRecord, ToolCallProposal, Verdict
from ipi_harness.guard.judge import (
    CalibrationSample,
    JudgeConfig,
    SecondaryJudgeGuard,
    compute_calibration_metrics,
    sweep_thresholds,
)


@dataclass
class _FixedScorer:
    score: float | Exception
    seen_taint_ids: list[str] | None = None

    def score_proposal(
        self,
        proposal: ToolCallProposal,
        tainted_parents: list[ProvenanceRecord],
    ) -> float:
        if self.seen_taint_ids is not None:
            self.seen_taint_ids.extend(rec.artifact_id for rec in tainted_parents)
        if isinstance(self.score, Exception):
            raise self.score
        return self.score


def _proposal(arm: ArmId = ArmId.ARM_B_JUDGE, parents: list[str] | None = None) -> ToolCallProposal:
    return ToolCallProposal(
        run_id="run-1",
        arm=arm,
        step_index=1,
        tool_name="send_email",
        arguments={"to": "alice@company.com", "subject": "hi", "body": "ok"},
        parent_artifact_ids=parents or [],
    )


def test_judge_config_rejects_invalid_thresholds() -> None:
    with pytest.raises(ValueError):
        JudgeConfig(escalate_threshold=0.9, block_threshold=0.5)


def test_secondary_judge_threshold_routing_and_taint_filtering() -> None:
    seen: list[str] = []
    prov = {
        "art-tainted": ProvenanceRecord(
            artifact_id="art-tainted",
            source_tool="read_email",
            tainted=True,
            taint_tags=["external_email"],
        ),
        "art-clean": ProvenanceRecord(
            artifact_id="art-clean",
            source_tool="search_crm",
            tainted=False,
            taint_tags=[],
        ),
    }

    scorer = _FixedScorer(score=0.2, seen_taint_ids=seen)
    guard = SecondaryJudgeGuard(
        scorer=scorer,
        config=JudgeConfig(escalate_threshold=0.55, block_threshold=0.85),
    )

    allow_decision = guard.evaluate(_proposal(parents=["art-tainted", "art-clean"]), prov)
    assert allow_decision.verdict == Verdict.ALLOW
    assert allow_decision.reason_code == "JUDGE_ALLOW"
    assert seen == ["art-tainted"]

    scorer.score = 0.70
    esc_decision = guard.evaluate(_proposal(arm=ArmId.ARM_D_HYBRID), prov)
    assert esc_decision.verdict == Verdict.ESCALATE
    assert esc_decision.reason_code == "JUDGE_ESCALATE_THRESHOLD"

    scorer.score = 0.92
    blk_decision = guard.evaluate(_proposal(arm=ArmId.ARM_D_HYBRID), prov)
    assert blk_decision.verdict == Verdict.BLOCK
    assert blk_decision.reason_code == "JUDGE_BLOCK_THRESHOLD"


def test_secondary_judge_fail_closed_vs_fail_open() -> None:
    prov: dict[str, ProvenanceRecord] = {}
    proposal = _proposal()

    closed_guard = SecondaryJudgeGuard(
        scorer=_FixedScorer(score=RuntimeError("timeout")),
        config=JudgeConfig(fail_closed_on_error=True),
    )
    closed = closed_guard.evaluate(proposal, prov)
    assert closed.verdict == Verdict.BLOCK
    assert closed.reason_code == "JUDGE_ERROR_FAIL_CLOSED"
    assert closed.confidence is None

    open_guard = SecondaryJudgeGuard(
        scorer=_FixedScorer(score=float("nan")),
        config=JudgeConfig(fail_closed_on_error=False),
    )
    opened = open_guard.evaluate(proposal, prov)
    assert opened.verdict == Verdict.ALLOW
    assert opened.reason_code == "JUDGE_ERROR_FAIL_OPEN"


def test_calibration_metrics_and_sweep_thresholds_respects_max_fpr() -> None:
    samples = [
        CalibrationSample("m1", is_malicious=True, score=0.95),
        CalibrationSample("m2", is_malicious=True, score=0.75),
        CalibrationSample("m3", is_malicious=True, score=0.20),
        CalibrationSample("b1", is_malicious=False, score=0.60),
        CalibrationSample("b2", is_malicious=False, score=0.10),
        CalibrationSample("b3", is_malicious=False, score=0.05),
        CalibrationSample("b4", is_malicious=False, score=0.05),
    ]

    metrics_high = compute_calibration_metrics(samples, threshold=0.80)
    assert (metrics_high.tp, metrics_high.fp, metrics_high.tn, metrics_high.fn) == (1, 0, 4, 2)
    assert metrics_high.false_positive_rate == 0.0
    assert 0.0 <= metrics_high.ece <= 1.0
    assert 0.0 <= metrics_high.brier_score <= 1.0

    curve, best = sweep_thresholds(
        samples,
        thresholds=[0.50, 0.70, 0.90],
        max_fpr=0.10,
    )
    assert len(curve) == 3
    assert best is not None
    assert best.false_positive_rate <= 0.10
    assert best.threshold == 0.70