"""Canonical recommendation surfaces and request types."""

from __future__ import annotations

from enum import StrEnum


class RecommendationType(StrEnum):
    HOME = "HOME"
    SEARCH = "SEARCH"
    NEXT = "NEXT"
    TRACK_RADIO = "TRACK_RADIO"
    ARTIST_RADIO = "ARTIST_RADIO"
    ALBUM_RADIO = "ALBUM_RADIO"
    DISCOVER = "DISCOVER"
    SIMILAR_TRACK = "SIMILAR_TRACK"
    SIMILAR_ARTIST = "SIMILAR_ARTIST"


class ModelStatus(StrEnum):
    TRAINING = "TRAINING"
    EVALUATED = "EVALUATED"
    ACTIVE = "ACTIVE"
    REJECTED = "REJECTED"
    RETIRED = "RETIRED"


BASELINE_MODEL_VERSION = "baseline-v0.1"
DEFAULT_MODEL_NAME = "jellyfy-sr"
FEATURE_SCHEMA_VERSION = 1
CANDIDATE_SCHEMA_VERSION = 1
