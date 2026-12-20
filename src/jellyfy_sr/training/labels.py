"""Auxiliary targets and graded ranking utility from the outcome vector."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class OutcomeVector:
    played: bool = False
    completion_ratio: float = 0.0
    skipped: bool = False
    skip_ratio: float | None = None
    completed: bool = False
    favorited: bool = False
    replayed_same_session: bool = False
    replayed_later: bool = False
    play_seconds: float = 0.0
    exposure_level: int = 0


# Playback long enough to count as a meaningful play (§25.1 / §26.1).
MEANINGFUL_COMPLETION = 0.25
MEANINGFUL_SECONDS = 30.0
EARLY_SKIP = 0.10
NEGATIVE_SKIP = 0.25
HIGH_COMPLETION = 0.75
VERY_HIGH_COMPLETION = 0.90
STRONG_EXPOSURE_LEVEL = 2


def _skip_depth(outcome: OutcomeVector) -> float | None:
    if outcome.skip_ratio is not None:
        return outcome.skip_ratio
    if outcome.skipped:
        return outcome.completion_ratio
    return None


def is_meaningful_play(outcome: OutcomeVector) -> bool:
    if not outcome.played and not outcome.completed:
        return False
    if outcome.completed or outcome.completion_ratio >= MEANINGFUL_COMPLETION:
        return True
    return outcome.play_seconds >= MEANINGFUL_SECONDS


def is_early_skip(outcome: OutcomeVector) -> bool:
    if not outcome.skipped:
        return False
    depth = _skip_depth(outcome)
    if depth is None:
        return True
    return depth <= NEGATIVE_SKIP


def is_strong_early_skip(outcome: OutcomeVector) -> bool:
    if not outcome.skipped:
        return False
    depth = _skip_depth(outcome)
    if depth is None:
        return outcome.completion_ratio <= EARLY_SKIP
    return depth <= EARLY_SKIP


def is_strong_preference(outcome: OutcomeVector) -> bool:
    return bool(
        outcome.favorited
        or outcome.replayed_later
        or outcome.replayed_same_session
        or outcome.completed
        or outcome.completion_ratio >= VERY_HIGH_COMPLETION
    )


def play_label(outcome: OutcomeVector) -> int | None:
    """1 = meaningful play; 0 = strong non-play; None = unlabeled."""
    if is_meaningful_play(outcome):
        return 1
    if is_strong_early_skip(outcome):
        return 0
    if not outcome.played and outcome.exposure_level >= STRONG_EXPOSURE_LEVEL:
        return 0
    return None


def skip_label(outcome: OutcomeVector) -> int | None:
    """1 = early skip; 0 = meaningful play; None = unlabeled."""
    if is_early_skip(outcome):
        return 1
    if is_meaningful_play(outcome):
        return 0
    return None


def preference_label(outcome: OutcomeVector) -> int | None:
    """1 = strong preference; 0 = rejection; None = unlabeled."""
    if is_strong_preference(outcome):
        return 1
    if is_early_skip(outcome):
        return 0
    if not outcome.played and outcome.exposure_level >= STRONG_EXPOSURE_LEVEL:
        return 0
    return None


def utility_label(outcome: OutcomeVector) -> float:
    """Graded ranking target in [0, 1]. Not the production hybridScore."""
    replay = outcome.replayed_same_session or outcome.replayed_later
    strong_positive = (
        outcome.completed or outcome.completion_ratio >= HIGH_COMPLETION or outcome.favorited
    )
    if replay and strong_positive:
        return 1.00
    if outcome.favorited:
        return 0.90
    if replay:
        return 0.90
    if outcome.completed or outcome.completion_ratio >= VERY_HIGH_COMPLETION:
        return 0.75
    if outcome.played and outcome.completion_ratio >= HIGH_COMPLETION:
        return 0.75
    if outcome.played and outcome.completion_ratio >= 0.50:
        return 0.60
    if outcome.skipped:
        depth = _skip_depth(outcome)
        ratio = depth if depth is not None else 0.0
        if ratio <= EARLY_SKIP:
            return 0.00
        if ratio <= NEGATIVE_SKIP:
            return 0.15
        if ratio <= 0.50:
            return 0.30
        return 0.45
    if not is_meaningful_play(outcome):
        if outcome.exposure_level >= STRONG_EXPOSURE_LEVEL:
            return 0.15
        return 0.30
    return 0.45


def relevance_grade(utility: float) -> int:
    """Integer LambdaRank grade 0..4 derived from utility."""
    if utility >= 0.90:
        return 4
    if utility >= 0.75:
        return 3
    if utility >= 0.60:
        return 2
    if utility >= 0.30:
        return 1
    return 0
