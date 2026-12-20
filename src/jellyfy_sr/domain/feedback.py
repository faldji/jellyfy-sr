"""Canonical outcome and event vocabularies."""

from __future__ import annotations

from enum import StrEnum


class ListeningEventType(StrEnum):
    PLAY_START = "PLAY_START"
    PLAY_PROGRESS = "PLAY_PROGRESS"
    PLAY_COMPLETE = "PLAY_COMPLETE"
    SKIP = "SKIP"
    PAUSE = "PAUSE"
    RESUME = "RESUME"
    REPLAY = "REPLAY"
    FAVORITE = "FAVORITE"
    UNFAVORITE = "UNFAVORITE"


class OutcomeStatus(StrEnum):
    OBSERVING = "OBSERVING"
    MATURE = "MATURE"
    TRAINING_READY = "TRAINING_READY"
