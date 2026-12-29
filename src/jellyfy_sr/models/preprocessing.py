"""Mean/scale preprocessing persisted with the model bundle."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from jellyfy_sr.features.schema import AUX_FEATURE_NAMES, RANKER_FEATURE_NAMES


@dataclass
class Preprocessor:
    feature_names: tuple[str, ...]
    mean: list[float]
    scale: list[float]
    feature_schema_version: int = 1

    def transform(self, rows: list[dict[str, float]]) -> np.ndarray:
        matrix = np.zeros((len(rows), len(self.feature_names)), dtype=np.float64)
        for index, row in enumerate(rows):
            for column, name in enumerate(self.feature_names):
                matrix[index, column] = float(row.get(name, 0.0))
        mean = np.asarray(self.mean, dtype=np.float64)
        scale = np.asarray(self.scale, dtype=np.float64)
        scale = np.where(np.abs(scale) < 1e-12, 1.0, scale)
        return (matrix - mean) / scale

    def column_index(self, name: str) -> int:
        return self.feature_names.index(name)


@dataclass
class BundlePreprocessing:
    aux: Preprocessor
    ranker: Preprocessor
    feature_schema_version: int = 1
    candidate_schema_version: int = 1
    model_schema_version: int = 1
    extra: dict = field(default_factory=dict)


def fit_preprocessor(rows: list[dict[str, float]], feature_names: tuple[str, ...], *, schema_version: int = 1) -> Preprocessor:
    if not rows:
        width = len(feature_names)
        return Preprocessor(feature_names, [0.0] * width, [1.0] * width, schema_version)
    matrix = np.zeros((len(rows), len(feature_names)), dtype=np.float64)
    for index, row in enumerate(rows):
        for column, name in enumerate(feature_names):
            matrix[index, column] = float(row.get(name, 0.0))
    mean = matrix.mean(axis=0)
    scale = matrix.std(axis=0)
    scale = np.where(scale < 1e-12, 1.0, scale)
    return Preprocessor(
        feature_names=feature_names,
        mean=mean.tolist(),
        scale=scale.tolist(),
        feature_schema_version=schema_version,
    )


def identity_preprocessor(feature_names: tuple[str, ...], *, schema_version: int = 1) -> Preprocessor:
    width = len(feature_names)
    return Preprocessor(feature_names, [0.0] * width, [1.0] * width, schema_version)


def fit_bundle_preprocessing(
    aux_rows: list[dict[str, float]],
    ranker_rows: list[dict[str, float]],
    *,
    feature_schema_version: int,
    candidate_schema_version: int,
) -> BundlePreprocessing:
    del ranker_rows
    return BundlePreprocessing(
        aux=fit_preprocessor(aux_rows, AUX_FEATURE_NAMES, schema_version=feature_schema_version),
        ranker=identity_preprocessor(RANKER_FEATURE_NAMES, schema_version=feature_schema_version),
        feature_schema_version=feature_schema_version,
        candidate_schema_version=candidate_schema_version,
    )
