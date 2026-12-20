from __future__ import annotations

from jellyfy_sr.training.metrics import ndcg_at_k, ranking_metrics, should_promote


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


def test_ranking_metrics_average_groups() -> None:
    metrics = ranking_metrics([([1.0, 0.0], [0.8, 0.2]), ([0.6, 0.0], [0.1, 0.9])])
    assert metrics["groups"] == 2.0
    assert 0.0 < metrics["ndcg_at_10"] < 1.0
