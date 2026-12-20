from __future__ import annotations

from jellyfy_sr.training.labels import (
    OutcomeVector,
    play_label,
    preference_label,
    relevance_grade,
    skip_label,
    utility_label,
)


def test_utility_rewards_replay_and_favorite() -> None:
    replay = OutcomeVector(played=True, completion_ratio=0.91, completed=True, replayed_later=True)
    favorite = OutcomeVector(played=True, completion_ratio=0.80, favorited=True)
    play = OutcomeVector(played=True, completion_ratio=0.62)
    skip = OutcomeVector(skipped=True, skip_ratio=0.05, completion_ratio=0.05)
    ignored = OutcomeVector(played=False, exposure_level=0)
    assert utility_label(replay) == 1.00
    assert utility_label(favorite) == 0.90
    assert utility_label(play) == 0.60
    assert utility_label(skip) == 0.00
    assert utility_label(ignored) == 0.30
    assert relevance_grade(utility_label(replay)) == 4
    assert relevance_grade(utility_label(skip)) == 0

    short = OutcomeVector(played=True, play_seconds=1.0, completion_ratio=0.01)
    assert utility_label(short) == 0.30
    heard = OutcomeVector(played=True, play_seconds=30.0, completion_ratio=0.05)
    assert utility_label(heard) == 0.45


def test_auxiliary_targets_are_not_forced_on_weak_evidence() -> None:
    weak = OutcomeVector(played=False, exposure_level=0)
    assert play_label(weak) is None
    assert skip_label(weak) is None
    assert preference_label(weak) is None

    strong_skip = OutcomeVector(skipped=True, skip_ratio=0.04, played=False)
    assert play_label(strong_skip) == 0
    assert skip_label(strong_skip) == 1
    assert preference_label(strong_skip) == 0

    complete = OutcomeVector(played=True, completed=True, completion_ratio=0.98, favorited=True)
    assert play_label(complete) == 1
    assert skip_label(complete) == 0
    assert preference_label(complete) == 1
