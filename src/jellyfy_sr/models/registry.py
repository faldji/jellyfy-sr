"""Model registry: evaluate, promote, reject, rollback."""

from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from sqlalchemy import select
from sqlalchemy.orm import Session

from jellyfy_sr.config import Settings
from jellyfy_sr.db.models import ModelVersion, TrainingRun
from jellyfy_sr.db.repositories import utcnow
from jellyfy_sr.domain.recommendation import DEFAULT_MODEL_NAME, ModelStatus
from jellyfy_sr.models.bundle import (
    ModelBundle,
    bundle_complete,
    copy_bundle,
    load_bundle,
    models_root,
)
from jellyfy_sr.training.metrics import should_promote

log = logging.getLogger(__name__)

MODEL_TYPE = "hybrid_lambdarank"


@dataclass
class PromotionResult:
    promoted: bool
    version: str
    reason: str
    previous: str | None = None


class ModelRegistry:
    def __init__(self, session: Session, settings: Settings) -> None:
        self.session = session
        self.settings = settings
        self.root = models_root(settings.training.models_dir)

    def record(
        self,
        *,
        version: str,
        status: ModelStatus,
        artifact_path: str | None,
        metrics: dict[str, Any] | None = None,
        hyperparameters: dict[str, Any] | None = None,
        examples: int | None = None,
        error: str | None = None,
        run_status: str = "COMPLETED",
    ) -> ModelVersion:
        row = self.get(version)
        if row is None:
            row = ModelVersion(
                name=DEFAULT_MODEL_NAME,
                version=version,
                model_type=MODEL_TYPE,
                status=status.value,
                artifact_path=artifact_path,
                metrics=metrics or {},
                hyperparameters=hyperparameters or {},
            )
            self.session.add(row)
            self.session.flush()
        else:
            row.status = status.value
            if artifact_path is not None:
                row.artifact_path = artifact_path
            if metrics is not None:
                row.metrics = metrics
            if hyperparameters is not None:
                row.hyperparameters = hyperparameters
        run = TrainingRun(
            model_version_id=row.id,
            completed_at=utcnow(),
            status=run_status,
            training_examples=examples,
            metrics=metrics or {},
            parameters=hyperparameters or {},
            error=error,
        )
        self.session.add(run)
        self.session.flush()
        return row

    def get(self, version: str) -> ModelVersion | None:
        return self.session.scalar(
            select(ModelVersion).where(ModelVersion.name == DEFAULT_MODEL_NAME, ModelVersion.version == version)
        )

    def active(self) -> ModelVersion | None:
        return self.session.scalar(
            select(ModelVersion).where(
                ModelVersion.name == DEFAULT_MODEL_NAME,
                ModelVersion.status == ModelStatus.ACTIVE.value,
            )
        )

    def promote(self, version: str, *, force: bool = False) -> PromotionResult:
        row = self.get(version)
        if row is None:
            raise KeyError(f"unknown model version {version}")
        source = Path(row.artifact_path) if row.artifact_path else self.root / "versions" / version
        if not bundle_complete(source):
            row.status = ModelStatus.REJECTED.value
            self.session.flush()
            return PromotionResult(False, version, "bundle artifacts are incomplete")
        current = self.active()
        allowed, reason = should_promote(
            row.metrics or {},
            current.metrics if current else None,
            minimum_relevant=self.settings.training.minimum_relevant_listens,
        )
        if current is not None and current.version == version:
            self._install_active(source)
            return PromotionResult(True, version, "already active", previous=version)
        if not force and not allowed:
            row.status = ModelStatus.REJECTED.value
            self.session.flush()
            log.info("Rejected %s: %s", version, reason)
            return PromotionResult(False, version, reason, previous=current.version if current else None)
        previous = current.version if current else None
        if current is not None and current.version != version:
            current.status = ModelStatus.RETIRED.value
        row.status = ModelStatus.ACTIVE.value
        row.activated_at = utcnow()
        self._install_active(source)
        self.session.flush()
        log.info("Promoted %s (%s)", version, reason)
        return PromotionResult(True, version, reason, previous=previous)

    def rollback(self) -> PromotionResult:
        current = self.active()
        previous = self._rollback_target(exclude=current.version if current else None)
        if previous is None:
            return PromotionResult(False, current.version if current else "", "no previous bundle to restore")
        return self.promote(previous.version, force=True)

    def load_active_bundle(self) -> ModelBundle | None:
        active_dir = self.root / "active"
        if not bundle_complete(active_dir):
            return None
        try:
            return load_bundle(active_dir)
        except Exception:
            log.exception("Failed to load active model bundle from %s", active_dir)
            return None

    def _install_active(self, source: Path) -> None:
        copy_bundle(source, self.root / "active")

    def _rollback_target(self, *, exclude: str | None) -> ModelVersion | None:
        rows = list(
            self.session.scalars(
                select(ModelVersion)
                .where(
                    ModelVersion.name == DEFAULT_MODEL_NAME,
                    ModelVersion.status.in_((ModelStatus.RETIRED.value, ModelStatus.EVALUATED.value)),
                )
                .order_by(ModelVersion.activated_at.is_(None), ModelVersion.activated_at.desc(), ModelVersion.created_at.desc())
            )
        )
        for row in rows:
            if exclude and row.version == exclude:
                continue
            path = Path(row.artifact_path) if row.artifact_path else self.root / "versions" / row.version
            if bundle_complete(path):
                return row
        return None
