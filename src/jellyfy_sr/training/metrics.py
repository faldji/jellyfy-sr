"""Offline ranking and behavioral metrics."""

from __future__ import annotations

import math
from collections import defaultdict
from collections.abc import Iterable, Sequence
from uuid import UUID

from jellyfy_sr.training.dataset import TrainingExample
from jellyfy_sr.training.labels import MEANINGFUL_COMPLETION

RELEVANT_UTILITY = 0.60
# A perfect NDCG on a handful of listens must not become the score to beat.
MIN_RELEVANT_ITEMS = 20


def dcg_at_k(relevances: Sequence[float], k: int) -> float:
    total = 0.0
    for index, relevance in enumerate(relevances[:k]):
        total += (2.0 ** float(relevance) - 1.0) / math.log2(index + 2.0)
    return total


def ndcg_at_k(utilities: Sequence[float], scores: Sequence[float], k: int = 10) -> float:
    if not utilities:
        return 0.0
    ranked = [utilities[index] for index in _order(scores)]
    ideal = sorted(utilities, reverse=True)
    denominator = dcg_at_k(ideal, k)
    if denominator <= 0.0:
        return 0.0
    return dcg_at_k(ranked, k) / denominator


def recall_at_k(
    utilities: Sequence[float],
    scores: Sequence[float],
    k: int,
    *,
    threshold: float = RELEVANT_UTILITY,
) -> float | None:
    relevant = {index for index, utility in enumerate(utilities) if utility >= threshold}
    if not relevant:
        return None
    top = set(_order(scores)[:k])
    return len(relevant & top) / len(relevant)


def mrr(
    utilities: Sequence[float],
    scores: Sequence[float],
    *,
    threshold: float = RELEVANT_UTILITY,
) -> float:
    for rank, index in enumerate(_order(scores), start=1):
        if utilities[index] >= threshold:
            return 1.0 / rank
    return 0.0


def hit_rate_at_k(
    utilities: Sequence[float],
    scores: Sequence[float],
    k: int,
    *,
    threshold: float = RELEVANT_UTILITY,
) -> float:
    top = _order(scores)[:k]
    return 1.0 if any(utilities[index] >= threshold for index in top) else 0.0


def ranking_metrics(groups: Iterable[tuple[Sequence[float], Sequence[float]]]) -> dict[str, float]:
    ndcgs: list[float] = []
    recall10: list[float] = []
    recall20: list[float] = []
    mrrs: list[float] = []
    hits: list[float] = []
    relevant_items = 0
    for utilities, scores in groups:
        if not utilities:
            continue
        relevant_items += sum(1 for utility in utilities if utility >= RELEVANT_UTILITY)
        ndcgs.append(ndcg_at_k(utilities, scores, 10))
        r10 = recall_at_k(utilities, scores, 10)
        r20 = recall_at_k(utilities, scores, 20)
        if r10 is not None:
            recall10.append(r10)
        if r20 is not None:
            recall20.append(r20)
        mrrs.append(mrr(utilities, scores))
        hits.append(hit_rate_at_k(utilities, scores, 10))
    return {
        "ndcg_at_10": _mean(ndcgs),
        "recall_at_10": _mean(recall10),
        "recall_at_20": _mean(recall20),
        "mrr": _mean(mrrs),
        "hit_rate_at_10": _mean(hits),
        "groups": float(len(ndcgs)),
        "relevant_items": float(relevant_items),
    }


def behavioral_metrics(examples: Sequence[TrainingExample], scores: Sequence[float], *, k: int = 10) -> dict[str, float]:
    by_request: dict[UUID, list[tuple[TrainingExample, float]]] = defaultdict(list)
    for example, score in zip(examples, scores, strict=True):
        by_request[example.request_id].append((example, score))
    plays = completes = skips = favorites = replays = considered = 0
    for group in by_request.values():
        ordered = sorted(group, key=lambda item: item[1], reverse=True)[:k]
        for example, _score in ordered:
            considered += 1
            outcome = example.outcome
            if outcome.played or is_playish(example):
                plays += 1
            if outcome.completed or outcome.completion_ratio >= 0.90:
                completes += 1
            if outcome.skipped:
                skips += 1
            if outcome.favorited:
                favorites += 1
            if outcome.replayed_later or outcome.replayed_same_session:
                replays += 1
    denom = max(1, considered)
    return {
        "play_rate": plays / denom,
        "completion_rate": completes / denom,
        "skip_rate": skips / denom,
        "favorite_rate": favorites / denom,
        "replay_rate": replays / denom,
        "recommendation_play_through_rate": completes / max(1, plays),
        "items": float(considered),
    }


def metrics_for_scored_examples(examples: Sequence[TrainingExample], scores: Sequence[float]) -> dict[str, float]:
    by_request: dict[UUID, list[tuple[float, float]]] = defaultdict(list)
    for example, score in zip(examples, scores, strict=True):
        by_request[example.request_id].append((example.utility, score))
    groups = [([u for u, _ in rows], [s for _, s in rows]) for rows in by_request.values()]
    ranking = ranking_metrics(groups)
    ranking.update(behavioral_metrics(examples, scores))
    return ranking


def gate_ndcg(metrics: dict | None) -> float | None:
    if not metrics:
        return None
    for key in ("ndcg_at_10",):
        if key in metrics and metrics[key] is not None:
            return float(metrics[key])
    test = metrics.get("test") if isinstance(metrics.get("test"), dict) else None
    if test and test.get("ndcg_at_10") is not None:
        return float(test["ndcg_at_10"])
    validation = metrics.get("validation") if isinstance(metrics.get("validation"), dict) else None
    if validation and validation.get("ndcg_at_10") is not None:
        return float(validation["ndcg_at_10"])
    return None


def relevant_support(metrics: dict | None) -> int | None:
    """How many test items had utility >= 0.60. Missing means the score is unsupported."""
    if not metrics:
        return None
    for source in (metrics.get("test"), metrics):
        if isinstance(source, dict) and source.get("relevant_items") is not None:
            return int(source["relevant_items"])
    return None


def should_promote(
    new_metrics: dict,
    current_metrics: dict | None,
    *,
    minimum_relevant: int = MIN_RELEVANT_ITEMS,
) -> tuple[bool, str]:
    new_ndcg = gate_ndcg(new_metrics)
    if new_ndcg is None:
        return False, "new model is missing NDCG@10"
    current_ndcg = gate_ndcg(current_metrics)
    if current_ndcg is None:
        return True, f"no active NDCG@10 to beat; new={new_ndcg:.4f}"
    new_support = relevant_support(new_metrics)
    if new_support is None or new_support < minimum_relevant:
        have = "an unknown number of" if new_support is None else str(new_support)
        return False, f"new model has {have} relevant test listens; need {minimum_relevant}"
    current_support = relevant_support(current_metrics)
    if current_support is None or current_support < minimum_relevant:
        have = "an unknown number of" if current_support is None else str(current_support)
        return True, (
            f"active model has {have} relevant test listens; "
            f"new={new_ndcg:.4f} on {new_support}"
        )
    if new_ndcg > current_ndcg:
        return True, f"NDCG@10 {new_ndcg:.4f} > {current_ndcg:.4f}"
    return False, f"NDCG@10 {new_ndcg:.4f} <= {current_ndcg:.4f}"


def is_playish(example: TrainingExample) -> bool:
    return example.outcome.played or example.outcome.completion_ratio >= MEANINGFUL_COMPLETION


def _order(scores: Sequence[float]) -> list[int]:
    return sorted(range(len(scores)), key=lambda index: (-float(scores[index]), index))


def _mean(values: Sequence[float]) -> float:
    if not values:
        return 0.0
    return float(sum(values) / len(values))
