"""Filesystem model-bundle I/O under models/versions/<id>/."""

from __future__ import annotations

import json
import warnings
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import joblib
from sklearn.exceptions import InconsistentVersionWarning

from jellyfy_sr.domain.recommendation import CANDIDATE_SCHEMA_VERSION, FEATURE_SCHEMA_VERSION
from jellyfy_sr.models.aux import AuxiliaryClassifier
from jellyfy_sr.models.preprocessing import BundlePreprocessing
from jellyfy_sr.models.ranker import load_ranker, save_ranker

ARTIFACT_NAMES = (
    "manifest.json",
    "play.joblib",
    "skip.joblib",
    "preference.joblib",
    "ranker.txt",
    "preprocessing.joblib",
)
MODEL_SCHEMA_VERSION = 1


@dataclass
class ModelBundle:
    model_version: str
    play: AuxiliaryClassifier
    skip: AuxiliaryClassifier
    preference: AuxiliaryClassifier
    ranker: Any
    preprocessing: BundlePreprocessing
    hybrid_lambda: float
    feature_schema_version: int = FEATURE_SCHEMA_VERSION
    candidate_schema_version: int = CANDIDATE_SCHEMA_VERSION
    model_schema_version: int = MODEL_SCHEMA_VERSION
    ranker_name: str = "lightgbm_lambdarank"
    created_at: str = ""
    metrics: dict[str, Any] | None = None
    baseline: dict[str, Any] | None = None

    def manifest(self) -> dict[str, Any]:
        return {
            "modelVersion": self.model_version,
            "featureSchemaVersion": self.feature_schema_version,
            "candidateSchemaVersion": self.candidate_schema_version,
            "modelSchemaVersion": self.model_schema_version,
            "ranker": self.ranker_name,
            "createdAt": self.created_at,
            "lambda": self.hybrid_lambda,
            "baseline": self.baseline or {},
            "metrics": self.metrics or {},
        }


def models_root(path: str | Path) -> Path:
    root = Path(path)
    (root / "versions").mkdir(parents=True, exist_ok=True)
    (root / "metadata").mkdir(parents=True, exist_ok=True)
    return root


def next_bundle_id(root: Path, when: datetime | None = None) -> str:
    when = when or datetime.now(timezone.utc)
    prefix = when.strftime("%Y-%m-%d")
    versions = root / "versions"
    versions.mkdir(parents=True, exist_ok=True)
    existing = {path.name for path in versions.iterdir() if path.is_dir() and path.name.startswith(prefix)}
    serial = 1
    while f"{prefix}-{serial:03d}" in existing:
        serial += 1
    return f"{prefix}-{serial:03d}"


def save_bundle(bundle: ModelBundle, root: Path) -> Path:
    root = models_root(root)
    target = root / "versions" / bundle.model_version
    target.mkdir(parents=True, exist_ok=False)
    (target / "manifest.json").write_text(json.dumps(bundle.manifest(), indent=2), encoding="utf-8")
    joblib.dump(bundle.play, target / "play.joblib")
    joblib.dump(bundle.skip, target / "skip.joblib")
    joblib.dump(bundle.preference, target / "preference.joblib")
    save_ranker(bundle.ranker, target / "ranker.txt")
    joblib.dump(bundle.preprocessing, target / "preprocessing.joblib")
    (root / "metadata" / f"{bundle.model_version}.json").write_text(
        json.dumps(bundle.metrics or {}, indent=2),
        encoding="utf-8",
    )
    return target


def bundle_complete(directory: Path) -> bool:
    return all((directory / name).is_file() for name in ARTIFACT_NAMES)


def load_bundle(directory: Path) -> ModelBundle:
    manifest = json.loads((directory / "manifest.json").read_text(encoding="utf-8"))
    with warnings.catch_warnings():
        warnings.simplefilter("error", InconsistentVersionWarning)
        preprocessing: BundlePreprocessing = joblib.load(directory / "preprocessing.joblib")
        return ModelBundle(
            model_version=str(manifest["modelVersion"]),
            play=joblib.load(directory / "play.joblib"),
            skip=joblib.load(directory / "skip.joblib"),
            preference=joblib.load(directory / "preference.joblib"),
            ranker=load_ranker(directory / "ranker.txt"),
            preprocessing=preprocessing,
            hybrid_lambda=float(manifest.get("lambda", 0.70)),
            feature_schema_version=int(manifest["featureSchemaVersion"]),
            candidate_schema_version=int(manifest["candidateSchemaVersion"]),
            model_schema_version=int(manifest["modelSchemaVersion"]),
            ranker_name=str(manifest.get("ranker", "lightgbm_lambdarank")),
            created_at=str(manifest.get("createdAt", "")),
            metrics=manifest.get("metrics") or {},
            baseline=manifest.get("baseline") or {},
        )


def validate_deployable_bundle(bundle: ModelBundle, expected_version: str) -> None:
    if bundle.model_version != expected_version:
        raise ValueError(f"bundle version {bundle.model_version} does not match registry version {expected_version}")
    for label, actual, expected in (
        ("feature", bundle.feature_schema_version, FEATURE_SCHEMA_VERSION),
        ("candidate", bundle.candidate_schema_version, CANDIDATE_SCHEMA_VERSION),
        ("model", bundle.model_schema_version, MODEL_SCHEMA_VERSION),
    ):
        if actual != expected:
            raise ValueError(f"{label} schema version {actual} does not match supported version {expected}")
