"""Surface quotas are recall budgets, not ranker weights."""

from __future__ import annotations

from jellyfy_sr.domain.candidate import (
    ARTIST_SIMILARITY,
    AUDIO_SIMILARITY,
    COLLABORATIVE,
    EXPLORATION,
    METADATA,
    PERSONAL,
    SESSION,
    TASTE,
)
from jellyfy_sr.domain.recommendation import RecommendationType

RADIO_DEFAULT = {
    ARTIST_SIMILARITY: 200,
    COLLABORATIVE: 150,
    AUDIO_SIMILARITY: 150,
    METADATA: 100,
    TASTE: 75,
    SESSION: 75,
    PERSONAL: 25,
    EXPLORATION: 25,
}

SURFACE_QUOTAS: dict[RecommendationType, dict[str, int]] = {
    RecommendationType.HOME: {
        PERSONAL: 150,
        TASTE: 150,
        COLLABORATIVE: 150,
        ARTIST_SIMILARITY: 125,
        METADATA: 100,
        AUDIO_SIMILARITY: 75,
        SESSION: 25,
        EXPLORATION: 25,
    },
    RecommendationType.NEXT: {
        SESSION: 200,
        AUDIO_SIMILARITY: 150,
        COLLABORATIVE: 150,
        TASTE: 100,
        ARTIST_SIMILARITY: 75,
        METADATA: 50,
        PERSONAL: 50,
        EXPLORATION: 25,
    },
    RecommendationType.TRACK_RADIO: {
        AUDIO_SIMILARITY: 200,
        COLLABORATIVE: 150,
        ARTIST_SIMILARITY: 125,
        METADATA: 100,
        TASTE: 75,
        SESSION: 75,
        PERSONAL: 25,
        EXPLORATION: 50,
    },
    RecommendationType.ARTIST_RADIO: dict(RADIO_DEFAULT),
    RecommendationType.ALBUM_RADIO: dict(RADIO_DEFAULT),
    RecommendationType.DISCOVER: {
        EXPLORATION: 200,
        METADATA: 150,
        ARTIST_SIMILARITY: 150,
        AUDIO_SIMILARITY: 100,
        TASTE: 75,
        COLLABORATIVE: 75,
        PERSONAL: 25,
        SESSION: 25,
    },
    RecommendationType.SEARCH: {
        METADATA: 300,
        TASTE: 100,
        COLLABORATIVE: 100,
        ARTIST_SIMILARITY: 100,
        PERSONAL: 50,
        AUDIO_SIMILARITY: 50,
        SESSION: 50,
        EXPLORATION: 50,
    },
    RecommendationType.SIMILAR_TRACK: {
        AUDIO_SIMILARITY: 200,
        METADATA: 150,
        ARTIST_SIMILARITY: 150,
        COLLABORATIVE: 150,
        TASTE: 50,
        SESSION: 50,
        PERSONAL: 25,
        EXPLORATION: 25,
    },
    RecommendationType.SIMILAR_ARTIST: {
        ARTIST_SIMILARITY: 250,
        COLLABORATIVE: 150,
        METADATA: 125,
        AUDIO_SIMILARITY: 100,
        TASTE: 75,
        SESSION: 50,
        PERSONAL: 25,
        EXPLORATION: 25,
    },
}


def quotas_for(surface: RecommendationType) -> dict[str, int]:
    return dict(SURFACE_QUOTAS.get(surface, RADIO_DEFAULT))
