"""Surface quotas are recall budgets, not ranker weights."""

from __future__ import annotations

from jellyfy_sr.domain.candidate import (
    ARTIST_SIMILARITY,
    AUDIO_SIMILARITY,
    EXPLORATION,
    METADATA,
    PERSONAL,
    SESSION,
    TASTE,
)
from jellyfy_sr.domain.recommendation import RecommendationType

# Radios recall around the seed; taste/personal/exploration are kept near zero so they
# do not dilute it. Session stays because radio sessions are seeded from the radio itself.
RADIO_DEFAULT = {
    ARTIST_SIMILARITY: 200,
    AUDIO_SIMILARITY: 200,
    METADATA: 100,
    SESSION: 50,
    TASTE: 10,
    PERSONAL: 0,
    EXPLORATION: 0,
}

SURFACE_QUOTAS: dict[RecommendationType, dict[str, int]] = {
    RecommendationType.HOME: {
        PERSONAL: 150,
        TASTE: 150,
        ARTIST_SIMILARITY: 125,
        METADATA: 100,
        AUDIO_SIMILARITY: 75,
        SESSION: 25,
        EXPLORATION: 25,
    },
    RecommendationType.NEXT: {
        SESSION: 200,
        AUDIO_SIMILARITY: 150,
        TASTE: 100,
        ARTIST_SIMILARITY: 75,
        METADATA: 50,
        PERSONAL: 50,
        EXPLORATION: 25,
    },
    RecommendationType.TRACK_RADIO: {
        AUDIO_SIMILARITY: 250,
        ARTIST_SIMILARITY: 125,
        METADATA: 100,
        SESSION: 50,
        TASTE: 10,
        PERSONAL: 0,
        EXPLORATION: 0,
    },
    RecommendationType.ARTIST_RADIO: dict(RADIO_DEFAULT),
    RecommendationType.ALBUM_RADIO: dict(RADIO_DEFAULT),
    RecommendationType.SEARCH: {
        METADATA: 300,
        TASTE: 100,
        ARTIST_SIMILARITY: 100,
        PERSONAL: 50,
        AUDIO_SIMILARITY: 50,
        SESSION: 50,
        EXPLORATION: 50,
    },
}


def quotas_for(surface: RecommendationType) -> dict[str, int]:
    return dict(SURFACE_QUOTAS.get(surface, RADIO_DEFAULT))
