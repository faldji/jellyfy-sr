"""Model registry: evaluate, promote, reject, rollback."""

from __future__ import annotations

import logging
import math
from dataclasses import dataclass
from datetime import timezone
from pathlib import Path
from typing import Any

from sqlalchemy import func, select
from sqlalchemy.orm import Session

from jellyfy_sr.config import Settings
from jellyfy_sr.db.models import ModelVersion, TrainingRun
from jellyfy_sr.db.repositories import utcnow
from jellyfy_sr.domain.recommendation import DEFAULT_MODEL_NAME, ModelStatus
from jellyfy_sr.models.bundle import (
    ModelBundle,
    bundle_complete,
    load_bundle,
    models_root,
    validate_deployable_bundle,
)
from jellyfy_sr.training.metrics import (
    behavioral_promotion_block,
    gate_ndcg,
    relevant_support,
    should_promote,
)

log = logging.getLogger(__name__)

MODEL_TYPE = "hybrid_lambdarank"
_PROMOTION_LOCK = 7463541025100


def active_model(session: Session) -> ModelVersion | None:
    return session.scalar(
        select(ModelVersion).where(
            ModelVersion.name == DEFAULT_MODEL_NAME,
            ModelVersion.status == ModelStatus.ACTIVE.value,
        )
    )


def model_artifact_path(root: Path, row: ModelVersion) -> Path:
    directory = Path(row.artifact_path) if row.artifact_path else root / "versions" / row.version
    versions = (root / "versions").resolve()
    resolved = directory.resolve()
    if resolved == versions or not resolved.is_relative_to(versions):
        raise ValueError(f"model bundle is outside the versioned artifact directory: {directory}")
    return directory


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
        return active_model(self.session)

    def _lock_activation(self) -> None:
        self.session.execute(select(func.pg_advisory_xact_lock(_PROMOTION_LOCK)))

    def promote(self, version: str, *, force: bool = False) -> PromotionResult:
        self._lock_activation()
        row = self.get(version)
        if row is None:
            raise KeyError(f"unknown model version {version}")
        current = self.active()
        try:
            source = model_artifact_path(self.root, row)
        except ValueError as exc:
            log.warning("Cannot promote model %s: %s", version, exc)
            return PromotionResult(False, version, str(exc))
        if not bundle_complete(source):
            if current is None or current.id != row.id:
                row.status = ModelStatus.REJECTED.value
                self.session.flush()
            return PromotionResult(False, version, "bundle artifacts are incomplete")
        try:
            from jellyfy_sr.models.hybrid import smoke_test_bundle  # hybrid imports this module

            bundle = load_bundle(source)
            validate_deployable_bundle(bundle, version)
            smoke_test_bundle(bundle)
        except Exception as exc:
            log.exception("Cannot promote model bundle %s from %s", version, source)
            if current is None or current.id != row.id:
                row.status = ModelStatus.REJECTED.value
                self.session.flush()
            return PromotionResult(False, version, f"invalid model bundle: {exc}")
        if current is not None and current.version == version:
            return PromotionResult(True, version, "already active", previous=version)
        candidate_metrics = row.metrics or {}
        current_metrics = None
        if current is not None and not force:
            self.session.refresh(current)
        if current is not None and not force and self.load_active_bundle() is None:
            comparison = candidate_metrics.get("baseline_comparison")
            if (
                not isinstance(comparison, dict)
                or not isinstance(comparison.get("candidate"), dict)
                or not isinstance(comparison.get("baseline"), dict)
            ):
                return PromotionResult(
                    False, version,
                    "the active model cannot be loaded and this bundle has no baseline comparison; retrain",
                    previous=current.version,
                )
            candidate_metrics = {"test": comparison["candidate"]}
            current_metrics = {"test": comparison["baseline"]}
        elif current is not None and not force:
            comparison = candidate_metrics.get("active_comparison")
            if (
                not isinstance(comparison, dict)
                or comparison.get("active_id") != str(current.id)
                or current.activated_at is None
                or comparison.get("active_activated_at")
                != current.activated_at.astimezone(timezone.utc).isoformat()
                or not isinstance(comparison.get("candidate"), dict)
                or not isinstance(comparison.get("active"), dict)
            ):
                return PromotionResult(
                    False, version,
                    "no comparable evaluation for the current active model; retrain with sufficient new outcomes",
                    previous=current.version,
                )
            candidate_metrics = {"test": comparison["candidate"]}
            current_metrics = {"test": comparison["active"]}
        if current_metrics is not None:
            current_ndcg = gate_ndcg(current_metrics)
            if (
                current_ndcg is None
                or not math.isfinite(current_ndcg)
                or not 0.0 <= current_ndcg <= 1.0
                or relevant_support(current_metrics) != relevant_support(candidate_metrics)
            ):
                return PromotionResult(
                    False, version, "invalid comparable evaluation for the serving ranker",
                    previous=current.version,
                )
        if force:
            allowed, reason = True, "forced promotion; evaluation gate bypassed"
        else:
            allowed, reason = should_promote(
                candidate_metrics,
                current_metrics,
                minimum_relevant=self.settings.training.minimum_relevant_listens,
            )
            if allowed and current_metrics is not None:
                block = behavioral_promotion_block(
                    candidate_metrics["test"],
                    current_metrics["test"],
                    minimum_items=self.settings.training.minimum_behavioral_items,
                    max_skip_increase=self.settings.training.max_skip_rate_increase,
                    max_completion_decrease=self.settings.training.max_completion_rate_decrease,
                )
                if block is not None:
                    allowed, reason = False, block
        if not force and not allowed:
            row.status = ModelStatus.REJECTED.value
            self.session.flush()
            log.info("Rejected %s: %s", version, reason)
            return PromotionResult(False, version, reason, previous=current.version if current else None)
        previous = current.version if current else None
        if current is not None and current.version != version:
            current.status = ModelStatus.RETIRED.value
            self.session.flush()
        row.status = ModelStatus.ACTIVE.value
        row.activated_at = utcnow()
        self.session.flush()
        log.info("Promoted %s (%s)", version, reason)
        return PromotionResult(True, version, reason, previous=previous)

    def rollback(self) -> PromotionResult:
        self._lock_activation()
        current = self.active()
        previous = self._rollback_target(exclude=current.version if current else None)
        if previous is None:
            return PromotionResult(False, current.version if current else "", "no previous bundle to restore")
        return self.promote(previous.version, force=True)

    def load_active_bundle(self) -> ModelBundle | None:
        row = self.active()
        if row is None:
            return None
        try:
            directory = model_artifact_path(self.root, row)
            bundle = load_bundle(directory)
            validate_deployable_bundle(bundle, row.version)
            return bundle
        except Exception:
            log.exception("Failed to load active model bundle %s", row.version)
            return None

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
            try:
                path = model_artifact_path(self.root, row)
            except ValueError:
                log.warning("Rollback candidate %s has an invalid artifact path", row.version)
                continue
            if not bundle_complete(path):
                continue
            try:
                validate_deployable_bundle(load_bundle(path), row.version)
            except Exception as exc:
                log.warning("Rollback candidate %s cannot be loaded: %s", row.version, exc)
                continue
            return row
        return None
