from __future__ import annotations

from datetime import datetime, timedelta, timezone
from uuid import uuid4

from jellyfy_sr.domain.candidate import Candidate
from jellyfy_sr.features.vector import FeatureVector
from jellyfy_sr.training.dataset import TrainingExample
from jellyfy_sr.training.labels import OutcomeVector
from jellyfy_sr.training.split import chronological_split


def _example(request_id, when: datetime, position: int = 0) -> TrainingExample:
    return TrainingExample(
        example_id=uuid4(),
        request_id=request_id,
        impression_id=uuid4(),
        user_id=uuid4(),
        track_id=uuid4(),
        server_id=uuid4(),
        session_id=None,
        surface="HOME",
        requested_at=when,
        features=FeatureVector(),
        outcome=OutcomeVector(),
        utility=0.45,
        play_target=None,
        skip_target=None,
        preference_target=None,
        baseline_score=0.4,
        position=position,
        exposure_level=0,
        candidate=Candidate(track_id=uuid4()),
    )


def test_chronological_split_keeps_requests_together_and_ordered() -> None:
    start = datetime(2026, 1, 1, tzinfo=timezone.utc)
    request_ids = [uuid4() for _ in range(10)]
    examples: list[TrainingExample] = []
    for index, request_id in enumerate(request_ids):
        when = start + timedelta(days=index)
        examples.append(_example(request_id, when, 0))
        examples.append(_example(request_id, when, 1))
    # Shuffle the list so a row-wise split would leak if it ignored request time.
    examples = list(reversed(examples))
    split = chronological_split(examples, train_fraction=0.70, validation_fraction=0.15, test_fraction=0.15)
    train_requests = {item.request_id for item in split.train}
    val_requests = {item.request_id for item in split.validation}
    test_requests = {item.request_id for item in split.test}
    assert train_requests.isdisjoint(val_requests)
    assert train_requests.isdisjoint(test_requests)
    assert val_requests.isdisjoint(test_requests)
    assert max(item.requested_at for item in split.train) <= min(item.requested_at for item in split.validation)
    assert max(item.requested_at for item in split.validation) <= min(item.requested_at for item in split.test)
    assert len(train_requests) == 7
    assert len(val_requests) == 1
    assert len(test_requests) == 2
