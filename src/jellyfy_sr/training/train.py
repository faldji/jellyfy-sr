"""Train auxiliary models + LambdaRank with chronological OOF predictions."""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from datetime import timezone
from typing import Any, Literal
from uuid import UUID

import numpy as np
from sklearn.model_selection import TimeSeriesSplit

from jellyfy_sr.config import Settings, get_settings
from jellyfy_sr.db.models import ModelVersion
from jellyfy_sr.db.repositories import utcnow
from jellyfy_sr.db.session import session_scope
from jellyfy_sr.domain.recommendation import CANDIDATE_SCHEMA_VERSION, FEATURE_SCHEMA_VERSION, ModelStatus
from jellyfy_sr.features.schema import encode_base, encode_ranker
from jellyfy_sr.models.aux import AuxiliaryClassifier, fit_play, fit_preference, fit_skip
from jellyfy_sr.models.bundle import ModelBundle, next_bundle_id, save_bundle
from jellyfy_sr.models.hybrid import HybridScorer
from jellyfy_sr.models.preprocessing import fit_bundle_preprocessing
from jellyfy_sr.models.ranker import fit_ranker, minmax_normalize_by_group, predict_ranker
from jellyfy_sr.models.registry import ModelRegistry
from jellyfy_sr.runtime_settings import settings_for_session
from jellyfy_sr.training.dataset import TrainingExample, build_dataset
from jellyfy_sr.training.evaluate import evaluate_bundle_on_examples, evaluate_examples
from jellyfy_sr.training.labels import relevance_grade
from jellyfy_sr.training.split import DatasetSplit, chronological_split

log = logging.getLogger(__name__)

TargetName = Literal["play_target", "skip_target", "preference_target"]


@dataclass
class TrainReport:
    status: str
    message: str
    bundle_id: str | None = None
    training_examples: int = 0
    metrics: dict[str, Any] = field(default_factory=dict)
    promoted: bool = False


def _base_row(example: TrainingExample) -> dict[str, float]:
    # Exposure level is raised by the play/skip events that also produce the labels,
    # and neither it nor position exists at serving time. Never feed them to a model.
    return encode_base(
        example.features,
        baseline_score=example.baseline_score,
        position=0.0,
        exposure_level=0.0,
        position_available=False,
        exposure_available=False,
    )


def _labeled_mask(examples: list[TrainingExample], attr: TargetName) -> np.ndarray:
    return np.array([getattr(example, attr) is not None for example in examples], dtype=bool)


def _labels(examples: list[TrainingExample], attr: TargetName) -> np.ndarray:
    return np.array([int(getattr(example, attr) or 0) for example in examples], dtype=np.int32)


def _group_order(examples: list[TrainingExample]) -> list[UUID]:
    seen: list[UUID] = []
    known: set[UUID] = set()
    for example in examples:
        if example.request_id not in known:
            known.add(example.request_id)
            seen.append(example.request_id)
    return seen


def group_sizes(examples: list[TrainingExample]) -> list[int]:
    sizes: list[int] = []
    current: UUID | None = None
    count = 0
    for example in examples:
        if current is None:
            current = example.request_id
            count = 1
            continue
        if example.request_id == current:
            count += 1
            continue
        sizes.append(count)
        current = example.request_id
        count = 1
    if current is not None:
        sizes.append(count)
    return sizes


def time_oof_predict(
    matrix: np.ndarray,
    labels: np.ndarray,
    labeled: np.ndarray,
    group_ids: list[UUID],
    unique_groups: list[UUID],
    *,
    fit,
    n_splits: int = 5,
    seed: int = 42,
) -> tuple[np.ndarray, np.ndarray]:
    """Walk-forward OOF: train only on earlier request groups."""
    del seed
    predictions = np.full(matrix.shape[0], np.nan, dtype=np.float64)
    available = np.zeros(matrix.shape[0], dtype=bool)
    n_groups = len(unique_groups)
    splits = min(n_splits, max(1, n_groups - 1))
    if splits < 2 or n_groups < 3:
        return predictions, available
    splitter = TimeSeriesSplit(n_splits=splits)
    index_of = {group: index for index, group in enumerate(unique_groups)}
    row_groups = np.array([index_of[group] for group in group_ids], dtype=np.int32)
    dummy = np.arange(n_groups)
    for train_idx, test_idx in splitter.split(dummy):
        train_set = set(train_idx.tolist())
        test_set = set(test_idx.tolist())
        train_mask = np.array([value in train_set for value in row_groups], dtype=bool) & labeled
        test_mask = np.array([value in test_set for value in row_groups], dtype=bool)
        if train_mask.sum() < 4 or len(np.unique(labels[train_mask])) < 2:
            continue
        model = fit(matrix[train_mask], labels[train_mask])
        predictions[test_mask] = model.predict_proba(matrix[test_mask])
        available[test_mask] = True
    return predictions, available


def _fit_aux(name: TargetName, matrix: np.ndarray, examples: list[TrainingExample], seed: int) -> AuxiliaryClassifier:
    mask = _labeled_mask(examples, name)
    labels = _labels(examples, name)
    if name == "play_target":
        factory = fit_play
    elif name == "skip_target":
        factory = fit_skip
    else:
        factory = fit_preference
    if not mask.any():
        return factory(np.zeros((0, matrix.shape[1])), np.zeros(0, dtype=np.int32), seed=seed)
    return factory(matrix[mask], labels[mask], seed=seed)


def train_bundle(examples: list[TrainingExample], settings: Settings) -> tuple[ModelBundle, dict[str, Any], DatasetSplit]:
    split = chronological_split(
        examples,
        train_fraction=settings.training.train_fraction,
        validation_fraction=settings.training.validation_fraction,
        test_fraction=settings.training.test_fraction,
    )
    train_rows = split.train
    if not train_rows:
        raise ValueError("no training examples in the chronological train split")

    seed = settings.training.random_seed
    np.random.seed(seed)
    aux_rows = [_base_row(example) for example in train_rows]
    # Placeholder ranker rows so the ranker scaler has the aux columns.
    placeholder_ranker = [
        encode_ranker(row, p_play=0.5, p_skip=0.5, p_preference=0.5, aux_available=False) for row in aux_rows
    ]
    preprocessing = fit_bundle_preprocessing(
        aux_rows,
        placeholder_ranker,
        feature_schema_version=FEATURE_SCHEMA_VERSION,
        candidate_schema_version=CANDIDATE_SCHEMA_VERSION,
    )
    train_aux = preprocessing.aux.transform(aux_rows)
    play = _fit_aux("play_target", train_aux, train_rows, seed)
    skip = _fit_aux("skip_target", train_aux, train_rows, seed)
    pref = _fit_aux("preference_target", train_aux, train_rows, seed)

    unique_groups = _group_order(train_rows)
    group_ids = [example.request_id for example in train_rows]
    oof_play, play_ok = time_oof_predict(
        train_aux,
        _labels(train_rows, "play_target"),
        _labeled_mask(train_rows, "play_target"),
        group_ids,
        unique_groups,
        fit=lambda x, y: fit_play(x, y, seed=seed),
        n_splits=settings.training.oof_folds,
        seed=seed,
    )
    oof_skip, skip_ok = time_oof_predict(
        train_aux,
        _labels(train_rows, "skip_target"),
        _labeled_mask(train_rows, "skip_target"),
        group_ids,
        unique_groups,
        fit=lambda x, y: fit_skip(x, y, seed=seed),
        n_splits=settings.training.oof_folds,
        seed=seed,
    )
    oof_pref, pref_ok = time_oof_predict(
        train_aux,
        _labels(train_rows, "preference_target"),
        _labeled_mask(train_rows, "preference_target"),
        group_ids,
        unique_groups,
        fit=lambda x, y: fit_preference(x, y, seed=seed),
        n_splits=settings.training.oof_folds,
        seed=seed,
    )
    train_play = np.where(play_ok, oof_play, play.prior)
    train_skip = np.where(skip_ok, oof_skip, skip.prior)
    train_pref = np.where(pref_ok, oof_pref, pref.prior)
    aux_available = play_ok & skip_ok & pref_ok

    ranker_rows = [
        encode_ranker(
            row,
            p_play=float(p_play),
            p_skip=float(p_skip),
            p_preference=float(p_pref),
            aux_available=bool(ok),
        )
        for row, p_play, p_skip, p_pref, ok in zip(
            aux_rows, train_play, train_skip, train_pref, aux_available, strict=True
        )
    ]
    preprocessing = fit_bundle_preprocessing(
        aux_rows,
        ranker_rows,
        feature_schema_version=FEATURE_SCHEMA_VERSION,
        candidate_schema_version=CANDIDATE_SCHEMA_VERSION,
    )
    train_rank = preprocessing.ranker.transform(ranker_rows)
    grades = np.array([relevance_grade(example.utility) for example in train_rows], dtype=np.int32)

    valid_payload = None
    if split.validation:
        val_scores = _predict_aux_and_rank_matrix(split.validation, preprocessing, play, skip, pref)
        valid_payload = (
            val_scores[0],
            np.array([relevance_grade(example.utility) for example in split.validation], dtype=np.int32),
            group_sizes(split.validation),
        )
    ranker = fit_ranker(train_rank, grades, group_sizes(train_rows), seed=seed, valid=valid_payload)

    blend = settings.recommendation.hybrid_lambda
    metrics: dict[str, Any] = {
        "train": _score_split(
            train_rows,
            preprocessing,
            play,
            skip,
            pref,
            ranker,
            blend,
            use_oof=(train_play, train_skip, train_pref, aux_available),
        ),
    }
    if split.validation:
        metrics["validation"] = _score_split(split.validation, preprocessing, play, skip, pref, ranker, blend)
    if split.test:
        metrics["test"] = _score_split(split.test, preprocessing, play, skip, pref, ranker, blend)
        # Gate used when the active bundle cannot load and the baseline is what is serving.
        metrics["baseline_comparison"] = {
            "candidate": metrics["test"],
            "baseline": evaluate_examples(split.test, [example.baseline_score for example in split.test]),
        }
    gate = metrics.get("test") or metrics.get("validation") or metrics.get("train") or {}
    metrics["ndcg_at_10"] = gate.get("ndcg_at_10", 0.0)
    metrics["groups"] = {
        "train": len(_group_order(split.train)),
        "validation": len(_group_order(split.validation)),
        "test": len(_group_order(split.test)),
    }

    created = utcnow().astimezone(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    bundle = ModelBundle(
        model_version="unassigned",
        play=play,
        skip=skip,
        preference=pref,
        ranker=ranker,
        preprocessing=preprocessing,
        hybrid_lambda=settings.recommendation.hybrid_lambda,
        created_at=created,
        metrics=metrics,
        baseline={"recent_exposure_penalty": settings.recommendation.recent_exposure_penalty},
        ranker_name=type(ranker).__name__,
    )
    return bundle, metrics, split


def _predict_aux_and_rank_matrix(examples, preprocessing, play, skip, pref):
    rows = [_base_row(example) for example in examples]
    aux = preprocessing.aux.transform(rows)
    p_play = play.predict_proba(aux)
    p_skip = skip.predict_proba(aux)
    p_pref = pref.predict_proba(aux)
    rank_rows = [
        encode_ranker(row, p_play=float(a), p_skip=float(b), p_preference=float(c), aux_available=True)
        for row, a, b, c in zip(rows, p_play, p_skip, p_pref, strict=True)
    ]
    return preprocessing.ranker.transform(rank_rows), p_play, p_skip, p_pref


def _score_split(examples, preprocessing, play, skip, pref, ranker, blend_lambda: float, use_oof=None) -> dict[str, float]:
    if use_oof is None:
        rank_matrix, *_ = _predict_aux_and_rank_matrix(examples, preprocessing, play, skip, pref)
    else:
        rows = [_base_row(example) for example in examples]
        oof_play, oof_skip, oof_pref, ok = use_oof
        rank_rows = [
            encode_ranker(row, p_play=float(a), p_skip=float(b), p_preference=float(c), aux_available=bool(flag))
            for row, a, b, c, flag in zip(rows, oof_play, oof_skip, oof_pref, ok, strict=True)
        ]
        rank_matrix = preprocessing.ranker.transform(rank_rows)
    raw = predict_ranker(ranker, rank_matrix)
    learned = minmax_normalize_by_group(
        np.asarray(raw, dtype=np.float64),
        [example.request_id for example in examples],
    )
    scores = [
        blend_lambda * float(learned[index]) + (1.0 - blend_lambda) * example.baseline_score
        for index, example in enumerate(examples)
    ]
    return evaluate_examples(examples, scores)


def _compare_with_active(
    bundle: ModelBundle,
    active_bundle: ModelBundle,
    active: ModelVersion,
    test_examples: list[TrainingExample],
    *,
    blend_lambda: float,
) -> dict[str, Any] | None:
    if active.activated_at is None:
        return None
    comparable = [
        example for example in test_examples if example.requested_at > active.activated_at
    ]
    return {
        "active_id": str(active.id),
        "active_activated_at": active.activated_at.astimezone(timezone.utc).isoformat(),
        "candidate": evaluate_bundle_on_examples(
            HybridScorer(bundle), comparable, blend_lambda=blend_lambda
        ),
        "active": evaluate_bundle_on_examples(
            HybridScorer(active_bundle), comparable, blend_lambda=blend_lambda
        ),
    }


def run_train(
    settings: Settings | None = None,
    *,
    promote: bool = False,
    dry_run: bool = False,
    sync: bool = False,
) -> TrainReport:
    settings = settings or get_settings()
    if not dry_run:
        if sync:
            from jellyfy_sr.jobs.sync import run_sync

            run_sync(settings=settings)
        from jellyfy_sr.jobs.outcomes import run_outcomes

        run_outcomes(settings=settings)

    with session_scope() as session:
        settings = settings_for_session(session, settings)
        examples = build_dataset(session, settings)
        if len(examples) < 4 or len({item.request_id for item in examples}) < 2:
            return TrainReport(
                status="skipped",
                message="insufficient TRAINING_READY examples",
                training_examples=len(examples),
            )
        try:
            bundle, metrics, split = train_bundle(examples, settings)
        except Exception as exc:
            log.exception("Training failed")
            return TrainReport(status="error", message=str(exc), training_examples=len(examples))
        if dry_run:
            return TrainReport(
                status="evaluated",
                message="dry-run: artifacts not written",
                training_examples=len(examples),
                metrics=metrics,
            )
        from jellyfy_sr.models.bundle import models_root

        registry = ModelRegistry(session, settings)
        active = registry.active()
        if active is not None:
            active_bundle = registry.load_active_bundle()
            if active_bundle is not None and active_bundle.model_version == active.version:
                comparison = _compare_with_active(
                    bundle, active_bundle, active, split.test,
                    blend_lambda=settings.recommendation.hybrid_lambda,
                )
                if comparison is not None:
                    metrics["active_comparison"] = comparison
        root = models_root(settings.training.models_dir)
        bundle.model_version = next_bundle_id(root)
        path = save_bundle(bundle, root)
        registry.record(
            version=bundle.model_version,
            status=ModelStatus.EVALUATED,
            artifact_path=str(path),
            metrics=metrics,
            hyperparameters={
                "hybrid_lambda": settings.recommendation.hybrid_lambda,
                "seed": settings.training.random_seed,
                "oof_folds": settings.training.oof_folds,
            },
            examples=len(examples),
        )
        promoted = False
        message = "evaluated"
        if promote:
            result = registry.promote(bundle.model_version)
            promoted = result.promoted
            message = result.reason
            if not result.promoted:
                return TrainReport(
                    status="rejected",
                    message=message,
                    bundle_id=bundle.model_version,
                    training_examples=len(examples),
                    metrics=metrics,
                    promoted=False,
                )
        return TrainReport(
            status="promoted" if promoted else "evaluated",
            message=message,
            bundle_id=bundle.model_version,
            training_examples=len(examples),
            metrics=metrics,
            promoted=promoted,
        )
