"""LightGBM LambdaRank with a linear auxiliary fallback for tiny datasets."""

from __future__ import annotations

import json
from collections import defaultdict
from collections.abc import Hashable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from jellyfy_sr.features.schema import RANKER_FEATURE_NAMES


@dataclass
class LinearAuxRanker:
    """Fallback when there are too few groups for LambdaRank."""

    weights: dict[str, float]
    feature_names: tuple[str, ...] = RANKER_FEATURE_NAMES

    def predict(self, matrix: np.ndarray) -> np.ndarray:
        names = list(self.feature_names)
        play = matrix[:, names.index("pPlay")] if "pPlay" in names else np.zeros(len(matrix))
        skip = matrix[:, names.index("pSkip")] if "pSkip" in names else np.zeros(len(matrix))
        pref = matrix[:, names.index("pPreference")] if "pPreference" in names else np.zeros(len(matrix))
        raw = (
            self.weights.get("pPlay", 0.55) * play
            + self.weights.get("pPreference", 0.30) * pref
            - self.weights.get("pSkip", 0.40) * skip
        )
        return np.clip((raw + 0.40) / 1.25, 0.0, 1.0)

    def save(self, path: Path) -> None:
        path.write_text(
            json.dumps({"type": "linear_aux", "weights": self.weights, "featureNames": list(self.feature_names)}),
            encoding="utf-8",
        )

    @classmethod
    def load(cls, path: Path) -> LinearAuxRanker:
        payload = json.loads(path.read_text(encoding="utf-8"))
        return cls(weights=payload["weights"], feature_names=tuple(payload.get("featureNames", RANKER_FEATURE_NAMES)))


class LightGBMRanker:
    def __init__(self, booster: Any) -> None:
        self.booster = booster

    def predict(self, matrix: np.ndarray) -> np.ndarray:
        if matrix.size == 0:
            return np.zeros(0, dtype=np.float64)
        return np.asarray(self.booster.predict(matrix), dtype=np.float64)

    def save(self, path: Path) -> None:
        self.booster.save_model(str(path))


def min_groups_for_lambdarank() -> int:
    return 3


def fit_ranker(
    matrix: np.ndarray,
    grades: np.ndarray,
    group_sizes: list[int],
    *,
    seed: int = 42,
    valid: tuple[np.ndarray, np.ndarray, list[int]] | None = None,
) -> Any:
    if matrix.shape[0] < 4 or len(group_sizes) < min_groups_for_lambdarank():
        return LinearAuxRanker(weights={"pPlay": 0.55, "pSkip": 0.40, "pPreference": 0.30})
    try:
        import lightgbm as lgb
    except ImportError:
        return LinearAuxRanker(weights={"pPlay": 0.55, "pSkip": 0.40, "pPreference": 0.30})

    params = {
        "objective": "lambdarank",
        "metric": "ndcg",
        "ndcg_eval_at": [10],
        "learning_rate": 0.05,
        "num_leaves": 15,
        "min_data_in_leaf": max(1, min(10, matrix.shape[0] // 20)),
        "verbosity": -1,
        "seed": seed,
        "deterministic": True,
        "force_row_wise": True,
    }
    train_set = lgb.Dataset(matrix, label=grades, group=group_sizes, feature_name=list(RANKER_FEATURE_NAMES))
    valid_sets = [train_set]
    valid_names = ["train"]
    callbacks = []
    if valid is not None:
        valid_x, valid_y, valid_groups = valid
        if valid_x.shape[0] > 0 and valid_groups:
            valid_set = lgb.Dataset(
                valid_x,
                label=valid_y,
                group=valid_groups,
                reference=train_set,
                feature_name=list(RANKER_FEATURE_NAMES),
            )
            valid_sets.append(valid_set)
            valid_names.append("valid")
            callbacks.append(lgb.early_stopping(15, verbose=False))
    rounds = 80 if matrix.shape[0] >= 80 else 30
    booster = lgb.train(
        params,
        train_set,
        num_boost_round=rounds,
        valid_sets=valid_sets,
        valid_names=valid_names,
        callbacks=callbacks,
    )
    return LightGBMRanker(booster)


def save_ranker(ranker: Any, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if isinstance(ranker, LinearAuxRanker):
        ranker.save(path)
        return
    ranker.save(path)


def load_ranker(path: Path) -> Any:
    head = path.read_text(encoding="utf-8", errors="ignore")[:32].lstrip()
    if head.startswith("{"):
        return LinearAuxRanker.load(path)
    import lightgbm as lgb

    return LightGBMRanker(lgb.Booster(model_file=str(path)))


def predict_ranker(ranker: Any, matrix: np.ndarray) -> np.ndarray:
    return np.asarray(ranker.predict(matrix), dtype=np.float64)


def minmax_normalize(values: np.ndarray) -> np.ndarray:
    if values.size == 0:
        return values
    low = float(np.min(values))
    high = float(np.max(values))
    if high - low < 1e-12:
        return np.full(values.shape, 0.5, dtype=np.float64)
    return (values - low) / (high - low)


def minmax_normalize_by_group(
    values: np.ndarray,
    group_ids: Sequence[Hashable],
) -> np.ndarray:
    values = np.asarray(values, dtype=np.float64)
    if len(values) != len(group_ids):
        raise ValueError("group_ids must match the number of ranker scores")
    normalized = np.empty_like(values)
    indices_by_group: dict[Hashable, list[int]] = defaultdict(list)
    for index, group_id in enumerate(group_ids):
        indices_by_group[group_id].append(index)
    for indices in indices_by_group.values():
        normalized[indices] = minmax_normalize(values[indices])
    return normalized
