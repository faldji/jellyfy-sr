"""Continuous cold-start: tasteStrength shifts weight from taste to content."""

from __future__ import annotations

from jellyfy_sr.policy.diversity import ScoredCandidate

NEW_USER = 0.25
EMERGING = 0.55


def apply_cold_start(items: list[ScoredCandidate]) -> list[ScoredCandidate]:
    if not items:
        return items
    strength = items[0].features.get("user.tasteStrength")
    if strength >= EMERGING:
        return items
    # 1 at brand-new, 0 once established.
    gap = 1.0 - (strength / EMERGING)
    content_w = 0.12 * gap
    novelty_w = 0.08 * gap
    personal_pen = 0.06 * gap if strength < NEW_USER else 0.03 * gap
    for item in items:
        features = item.features
        content = max(
            features.usable("genreSimilarity"),
            features.usable("tagSimilarity"),
            features.usable("titleSimilarity"),
            features.usable("queryMatchSimilarity"),
            features.usable("artistSimilarity"),
            features.usable("audioSimilarity"),
        )
        familiar_taste = features.usable("longTermTasteSimilarity")
        item.relevance = max(
            0.0,
            min(
                1.0,
                item.relevance
                + content_w * content
                + novelty_w * features.get("novelty")
                - personal_pen * familiar_taste,
            ),
        )
        item.final = item.relevance
    return items
