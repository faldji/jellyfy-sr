"""Pre-ranking candidate filters. Diversity is not applied here."""

from __future__ import annotations

from jellyfy_sr.candidates.catalog import CatalogSnapshot
from jellyfy_sr.domain.candidate import Candidate, RecommendationContext
from jellyfy_sr.domain.recommendation import RecommendationType

NO_IMMEDIATE_REPEAT = {
    RecommendationType.NEXT,
    RecommendationType.TRACK_RADIO,
    RecommendationType.ARTIST_RADIO,
    RecommendationType.ALBUM_RADIO,
    RecommendationType.SIMILAR_TRACK,
}


def filter_candidates(
    candidates: list[Candidate],
    context: RecommendationContext,
    catalog: CatalogSnapshot,
) -> list[Candidate]:
    blocked: set = set()
    if context.surface in NO_IMMEDIATE_REPEAT and context.current_track_id is not None:
        blocked.add(context.current_track_id)
    if context.surface is RecommendationType.NEXT and context.seed_track_id is not None:
        blocked.add(context.seed_track_id)

    kept: list[Candidate] = []
    for candidate in candidates:
        track = catalog.tracks.get(candidate.track_id)
        if track is None:
            continue
        if candidate.track_id in blocked:
            continue
        kept.append(candidate)
    return kept
