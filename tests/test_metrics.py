from __future__ import annotations

from types import SimpleNamespace
from uuid import uuid4

import pytest

from jellyfy_sr.features.vector import FeatureVector
from jellyfy_sr.training.evaluate import evaluate_examples
from jellyfy_sr.training.metrics import (
    behavioral_promotion_block, ndcg_at_k, ranking_metrics, should_promote,
)


def test_perfect_ranking_has_unit_ndcg() -> None:
    utilities = [1.0, 0.6, 0.0]
    scores = [0.9, 0.5, 0.1]
    assert ndcg_at_k(utilities, scores, k=3) == 1.0


def test_inverted_ranking_is_worse_than_perfect() -> None:
    utilities = [1.0, 0.0]
    perfect = ndcg_at_k(utilities, [1.0, 0.0], k=2)
    inverted = ndcg_at_k(utilities, [0.0, 1.0], k=2)
    assert inverted < perfect


def _supported(ndcg: float, relevant: int = 20) -> dict:
    return {"ndcg_at_10": ndcg, "test": {"ndcg_at_10": ndcg, "relevant_items": relevant}}


def test_worse_model_is_rejected() -> None:
    allowed, reason = should_promote(_supported(0.58), _supported(0.61))
    assert allowed is False
    assert "0.5800" in reason

    allowed, reason = should_promote(_supported(0.64), _supported(0.61))
    assert allowed is True


def test_thin_ndcg_does_not_block_a_supported_model() -> None:
    allowed, reason = should_promote(_supported(0.50, relevant=3), {"ndcg_at_10": 1.0, "test": {"ndcg_at_10": 1.0}})
    assert allowed is False
    assert "3" in reason

    allowed, reason = should_promote(_supported(0.50), {"ndcg_at_10": 1.0})
    assert allowed is True


def test_first_model_still_needs_minimum_test_support() -> None:
    allowed, reason = should_promote(_supported(0.99, relevant=3), None)
    assert allowed is False
    assert "need 20" in reason

    allowed, reason = should_promote(_supported(0.50), None)
    assert allowed is True
    assert "no active NDCG@10 to beat" in reason


def test_invalid_candidate_ndcg_cannot_be_promoted() -> None:
    for ndcg in (float("nan"), float("inf"), -0.1, 1.1):
        allowed, _ = should_promote(_supported(ndcg), None)
        assert not allowed


@pytest.mark.parametrize(
    ("changes", "message"),
    [
        ({"items": 99.0}, "mismatched"),
        ({"skip_rate": 0.151}, "skip rate"),
        ({"completion_rate": 0.749}, "completion rate"),
        ({"skip_rate": float("nan")}, "invalid"),
        ({"completion_rate": None}, "missing"),
    ],
)
def test_behavioral_guardrail_blocks_regressions_and_invalid_metrics(changes, message) -> None:
    current = {"items": 100.0, "skip_rate": 0.10, "completion_rate": 0.80}
    candidate = {**current, **changes}
    reason = behavioral_promotion_block(
        candidate, current, minimum_items=100,
        max_skip_increase=0.05, max_completion_decrease=0.05,
    )
    assert message in reason


def test_behavioral_guardrail_requires_support_and_accepts_threshold_boundary() -> None:
    current = {"items": 99.0, "skip_rate": 0.10, "completion_rate": 0.80}
    candidate = {**current, "skip_rate": 0.15, "completion_rate": 0.75}
    kwargs = {"minimum_items": 100, "max_skip_increase": 0.05, "max_completion_decrease": 0.05}
    assert "need 100" in behavioral_promotion_block(candidate, current, **kwargs)
    candidate["items"] = current["items"] = 100.0
    assert behavioral_promotion_block(candidate, current, **kwargs) is None


def test_ranking_metrics_average_groups() -> None:
    metrics = ranking_metrics([([1.0, 0.0], [0.8, 0.2]), ([0.6, 0.0], [0.1, 0.9])])
    assert metrics["groups"] == 2.0
    assert 0.0 < metrics["ndcg_at_10"] < 1.0


def test_evaluation_reports_history_regimes() -> None:
    strengths = (0.0, 0.1, 0.3, 0.8)
    examples = []
    for strength in strengths:
        features = FeatureVector()
        features.set("user.tasteStrength", strength)
        examples.append(
            SimpleNamespace(
                request_id=uuid4(),
                utility=1.0,
                features=features,
                outcome=SimpleNamespace(
                    played=True,
                    completion_ratio=1.0,
                    completed=True,
                    skipped=False,
                    favorited=False,
                    replayed_later=False,
                    replayed_same_session=False,
                ),
            )
        )

    metrics = evaluate_examples(examples, [1.0] * len(examples))

    regimes = metrics["history_regimes"]
    assert regimes["new_user"]["groups"] == 1.0
    assert regimes["very_low_history"]["groups"] == 1.0
    assert regimes["emerging"]["groups"] == 1.0
    assert regimes["established"]["groups"] == 1.0


def test_empty_evaluation_reports_unsupported_history_regimes() -> None:
    metrics = evaluate_examples([], [])

    assert set(metrics["history_regimes"]) == {
        "new_user",
        "very_low_history",
        "emerging",
        "established",
    }
    assert all(regime["groups"] == 0.0 for regime in metrics["history_regimes"].values())
