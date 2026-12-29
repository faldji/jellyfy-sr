"""Post-ranking exploration slotting. Not random noise on the ranker."""

from __future__ import annotations

from jellyfy_sr.domain.candidate import EXPLORATION
from jellyfy_sr.policy.diversity import ScoredCandidate


def apply_exploration(
    items: list[ScoredCandidate],
    *,
    limit: int,
    rate: float,
) -> list[ScoredCandidate]:
    if not items or limit <= 0:
        return []
    rate = min(max(rate, 0.0), 0.5)
    explore_slots = int(round(limit * rate))
    exploit_slots = max(1, limit - explore_slots)
    exploit = items[:exploit_slots]
    chosen = {item.candidate.track_id for item in exploit}
    quality_floor = _quality_floor(items)
    explore: list[ScoredCandidate] = []
    for item in items[exploit_slots:]:
        if item.candidate.track_id in chosen:
            continue
        if item.relevance < quality_floor:
            continue
        from_explore = EXPLORATION in item.candidate.sources or item.features.get("novelty") >= 0.5
        if not from_explore:
            continue
        explore.append(item)
        chosen.add(item.candidate.track_id)
        if len(explore) >= explore_slots:
            break
    mixed = exploit + explore
    if len(mixed) < limit:
        for item in items:
            if item.candidate.track_id in chosen:
                continue
            mixed.append(item)
            chosen.add(item.candidate.track_id)
            if len(mixed) >= limit:
                break
    return mixed[:limit]


def _quality_floor(items: list[ScoredCandidate]) -> float:
    scores = sorted(item.relevance for item in items)
    mid = scores[len(scores) // 2]
    return max(0.05, mid * 0.4)
