from __future__ import annotations

from datetime import datetime, timedelta, timezone
from uuid import UUID, uuid4

import numpy as np
import pytest

from jellyfy_sr.config import Settings, TrainingSettings
from jellyfy_sr.domain.candidate import PERSONAL, Candidate, RecommendationContext, scored
from jellyfy_sr.domain.recommendation import RecommendationType
from jellyfy_sr.features.builder import FeatureBuilder
from jellyfy_sr.features.schema import BASE_FEATURE_NAMES
from jellyfy_sr.features.vector import FeatureVector
from jellyfy_sr.models.aux import AuxiliaryClassifier
from jellyfy_sr.models.bundle import load_bundle, save_bundle
from jellyfy_sr.models.hybrid import HybridScorer
from jellyfy_sr.models.ranker import minmax_normalize_by_group
from jellyfy_sr.training.dataset import TrainingExample
from jellyfy_sr.training.evaluate import evaluate_bundle_on_examples
from jellyfy_sr.training.labels import OutcomeVector
from jellyfy_sr.training.train import _base_row, _compare_with_active, time_oof_predict, train_bundle


def _example(
    *,
    request_id: UUID,
    when: datetime,
    position: int,
    quality: float,
) -> TrainingExample:
    features = FeatureVector()
    features.set("artistSimilarity", quality)
    features.set("longTermTasteSimilarity", quality)
    features.set("audioSimilarity", quality * 0.8)
    features.set("novelty", max(0.0, 1.0 - quality))
    features.set("generatorAgreement", 0.4)
    features.set("user.tasteStrength", 0.6)
    if quality >= 0.75:
        outcome = OutcomeVector(played=True, completed=True, completion_ratio=0.95, favorited=True)
        utility = 0.90
        play, skip, pref = 1, 0, 1
    elif quality >= 0.4:
        outcome = OutcomeVector(played=True, completion_ratio=0.62)
        utility = 0.60
        play, skip, pref = 1, 0, None
    else:
        outcome = OutcomeVector(skipped=True, skip_ratio=0.05, completion_ratio=0.05)
        utility = 0.00
        play, skip, pref = 0, 1, 0
    track_id = uuid4()
    return TrainingExample(
        example_id=uuid4(),
        request_id=request_id,
        impression_id=uuid4(),
        user_id=uuid4(),
        track_id=track_id,
        server_id=uuid4(),
        session_id=None,
        surface="HOME",
        requested_at=when,
        features=features,
        outcome=outcome,
        utility=utility,
        play_target=play,
        skip_target=skip,
        preference_target=pref,
        baseline_score=0.25 + 0.5 * quality,
        position=position,
        exposure_level=2 if position == 0 else 1,
        candidate=Candidate(track_id=track_id, sources={PERSONAL}, source_scores={PERSONAL: quality}),
    )


def make_examples(n_requests: int = 24, n_items: int = 5) -> list[TrainingExample]:
    start = datetime(2026, 1, 1, tzinfo=timezone.utc)
    examples: list[TrainingExample] = []
    for index in range(n_requests):
        request_id = uuid4()
        when = start + timedelta(hours=index)
        for position in range(n_items):
            quality = 1.0 - position / max(1, n_items - 1)
            examples.append(_example(request_id=request_id, when=when, position=position, quality=quality))
    return examples


def test_oof_never_trains_on_future_groups() -> None:
    n_groups = 10
    rows_per = 4
    group_ids = []
    unique = []
    matrix_rows = []
    labels = []
    labeled = []
    for group_index in range(n_groups):
        group = uuid4()
        unique.append(group)
        for _ in range(rows_per):
            group_ids.append(group)
            matrix_rows.append([float(group_index), 1.0])
            labels.append(group_index % 2)
            labeled.append(True)
    trained_on: list[set[int]] = []

    def fit(matrix: np.ndarray, _labels: np.ndarray) -> AuxiliaryClassifier:
        trained_on.append(set(matrix[:, 0].astype(int).tolist()))
        model = AuxiliaryClassifier("probe")
        model.prior = 0.5
        return model

    preds, available = time_oof_predict(
        np.asarray(matrix_rows, dtype=np.float64),
        np.asarray(labels, dtype=np.int32),
        np.asarray(labeled, dtype=bool),
        group_ids,
        unique,
        fit=fit,
        n_splits=4,
    )
    assert trained_on
    for seen in trained_on:
        assert max(seen) < n_groups - 1
    first = [index for index, group in enumerate(group_ids) if group == unique[0]]
    last = [index for index, group in enumerate(group_ids) if group == unique[-1]]
    assert not available[first].any()
    assert available[last].all()
    assert np.isnan(preds[first]).all()


def test_ranker_scores_are_normalized_within_each_request() -> None:
    groups = [uuid4(), uuid4()]
    scores = minmax_normalize_by_group(
        np.asarray([0.0, 10.0, 100.0, 200.0]),
        [groups[0], groups[0], groups[1], groups[1]],
    )
    assert scores.tolist() == [0.0, 1.0, 0.0, 1.0]


def test_bundle_evaluation_passes_request_groups() -> None:
    examples = make_examples(n_requests=2, n_items=2)
    observed = []

    class Scorer:
        def learned_scores(self, features, *, baselines, group_ids):
            observed.extend(group_ids)
            return [0.5] * len(features)

    evaluate_bundle_on_examples(Scorer(), examples, blend_lambda=0.7)
    assert observed == [example.request_id for example in examples]


def test_comparison_uses_same_post_activation_holdout(monkeypatch) -> None:
    from types import SimpleNamespace

    examples = make_examples(n_requests=4, n_items=2)
    active = SimpleNamespace(
        id=uuid4(), activated_at=examples[1].requested_at + timedelta(hours=1)
    )
    candidate, current = object(), object()
    scored = []
    monkeypatch.setattr("jellyfy_sr.training.train.HybridScorer", lambda bundle: bundle)

    def evaluate(scorer, rows, *, blend_lambda):
        scored.append((scorer, list(rows), blend_lambda))
        return {"ndcg_at_10": 0.5, "relevant_items": len(rows)}

    monkeypatch.setattr("jellyfy_sr.training.train.evaluate_bundle_on_examples", evaluate)
    result = _compare_with_active(candidate, current, active, examples, blend_lambda=0.7)
    assert result["active_id"] == str(active.id)
    assert result["active_activated_at"] == active.activated_at.isoformat()
    assert [entry[0] for entry in scored] == [candidate, current]
    assert scored[0][1] == scored[1][1] == examples[4:]
    assert scored[0][2] == scored[1][2] == 0.7


def test_train_bundle_is_reproducible_and_saves_artifacts(tmp_path) -> None:
    examples = make_examples()
    settings = Settings(training=TrainingSettings(models_dir=str(tmp_path), random_seed=42, oof_folds=4))
    first, metrics, split = train_bundle(examples, settings)
    second, _, _ = train_bundle(examples, settings)
    assert split.train
    assert "ndcg_at_10" in metrics
    assert first.play is not None
    first.model_version = "2026-08-14-001"
    second.model_version = "2026-08-14-001"
    path = save_bundle(first, tmp_path)
    with pytest.raises(FileExistsError):
        save_bundle(second, tmp_path)
    loaded = load_bundle(path)
    assert loaded.model_version == "2026-08-14-001"
    assert (path / "preprocessing.joblib").is_file()
    scorer = HybridScorer.try_load(path)
    assert scorer is not None
    learned = scorer.learned_scores(
        [example.features for example in split.test[:5] or split.train[:5]],
        baselines=[example.baseline_score for example in split.test[:5] or split.train[:5]],
    )
    assert len(learned) == 5
    assert all(0.0 <= value <= 1.0 for value in learned)
    assert evaluate_bundle_on_examples(scorer, split.test, blend_lambda=0.7) == metrics["test"]
    assert metrics["baseline_comparison"]["candidate"] == metrics["test"]
    assert metrics["baseline_comparison"]["baseline"]["relevant_items"] == metrics["test"]["relevant_items"]
    # Same seed, same data -> same test NDCG within numeric tolerance.
    assert abs(first.metrics["ndcg_at_10"] - second.metrics["ndcg_at_10"]) < 1e-6


def test_base_features_ignore_outcome_dependent_exposure_and_position() -> None:
    first, second = make_examples(n_requests=1, n_items=2)
    second.features, second.baseline_score = first.features, first.baseline_score
    assert (first.position, first.exposure_level) != (second.position, second.exposure_level)
    assert _base_row(first) == _base_row(second)


def test_feature_schema_covers_builder() -> None:
    from jellyfy_sr.candidates.catalog import CatalogSnapshot, TrackView

    user = uuid4()
    track = TrackView(uuid4(), None, None, "X", 2001, ("rock",), (), 180000)
    catalog = CatalogSnapshot(tracks={track.id: track}, artists={}, user_tracks={}, user_artists={}, all_user_tracks={})
    context = RecommendationContext(user_id=user, server_id=uuid4(), surface=RecommendationType.HOME)
    features = FeatureBuilder(catalog).build(context, scored(track.id, PERSONAL, 1.0), datetime(2026, 8, 1, tzinfo=timezone.utc))
    assert set(features.values) == set(BASE_FEATURE_NAMES)
