"""Post-ranking diversity: soft artist/album penalties, not a hard filter."""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass

from jellyfy_sr.candidates.catalog import CatalogSnapshot
from jellyfy_sr.domain.candidate import Candidate
from jellyfy_sr.features.vector import FeatureVector
from jellyfy_sr.policy.duplicates import version_key


@dataclass
class ScoredCandidate:
    candidate: Candidate
    features: FeatureVector
    relevance: float
    final: float = 0.0
    baseline: float | None = None
    learned: float | None = None


def apply_diversity(items: list[ScoredCandidate], catalog: CatalogSnapshot) -> list[ScoredCandidate]:
    remaining = list(items)
    selected: list[ScoredCandidate] = []
    artists: Counter[object] = Counter()
    albums: Counter[object] = Counter()
    versions: Counter[object] = Counter()
    while remaining:
        def penalized(item: ScoredCandidate) -> float:
            track = catalog.tracks.get(item.candidate.track_id)
            artist_pen = 0.15 * artists[track.artist_id] if track and track.artist_id else 0.0
            album_pen = 0.10 * albums[track.album_id] if track and track.album_id else 0.0
            version_pen = 0.25 * versions[version_key(track)] if track else 0.0
            return item.relevance - artist_pen - album_pen - version_pen

        best = max(remaining, key=penalized)
        remaining.remove(best)
        best.final = max(0.0, min(1.0, penalized(best)))
        selected.append(best)
        track = catalog.tracks.get(best.candidate.track_id)
        if track and track.artist_id:
            artists[track.artist_id] += 1
        if track and track.album_id:
            albums[track.album_id] += 1
        if track:
            versions[version_key(track)] += 1
    return selected
