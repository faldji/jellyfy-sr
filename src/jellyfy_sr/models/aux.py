"""Play, skip, and strong-preference auxiliary classifiers."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from sklearn.linear_model import LogisticRegression

DEFAULT_PRIOR = 0.5


@dataclass
class AuxiliaryClassifier:
    name: str
    prior: float = DEFAULT_PRIOR
    model: LogisticRegression | None = None
    random_state: int = 42
    _fitted: bool = field(default=False, init=False, repr=False)

    def fit(self, matrix: np.ndarray, labels: np.ndarray) -> AuxiliaryClassifier:
        labels = np.asarray(labels, dtype=np.int32)
        if labels.size == 0:
            self.model = None
            self.prior = DEFAULT_PRIOR
            self._fitted = True
            return self
        self.prior = float(np.mean(labels))
        if len(np.unique(labels)) < 2 or labels.size < 4:
            self.model = None
            self._fitted = True
            return self
        estimator = LogisticRegression(
            max_iter=200,
            solver="lbfgs",
            random_state=self.random_state,
            class_weight="balanced",
        )
        estimator.fit(matrix, labels)
        self.model = estimator
        self._fitted = True
        return self

    def predict_proba(self, matrix: np.ndarray) -> np.ndarray:
        if matrix.size == 0:
            return np.zeros(0, dtype=np.float64)
        if self.model is None:
            return np.full(matrix.shape[0], self.prior, dtype=np.float64)
        probabilities = self.model.predict_proba(matrix)
        classes = list(self.model.classes_)
        if 1 in classes:
            return probabilities[:, classes.index(1)].astype(np.float64)
        return np.full(matrix.shape[0], self.prior, dtype=np.float64)


def fit_play(matrix: np.ndarray, labels: np.ndarray, *, seed: int = 42) -> AuxiliaryClassifier:
    return AuxiliaryClassifier("play", random_state=seed).fit(matrix, labels)


def fit_skip(matrix: np.ndarray, labels: np.ndarray, *, seed: int = 42) -> AuxiliaryClassifier:
    return AuxiliaryClassifier("skip", random_state=seed).fit(matrix, labels)


def fit_preference(matrix: np.ndarray, labels: np.ndarray, *, seed: int = 42) -> AuxiliaryClassifier:
    return AuxiliaryClassifier("preference", random_state=seed).fit(matrix, labels)
