"""Admin snapshot and one-at-a-time manual jobs."""

from __future__ import annotations

import logging
import threading
import time
import uuid
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from typing import Any, Callable

from sqlalchemy import func, select
from sqlalchemy.orm import Session

from jellyfy_sr.api.diagnose import diagnose, reading
from jellyfy_sr.config import Settings, get_settings
from jellyfy_sr.db.models import (
    Album,
    Artist,
    ListeningEvent,
    ModelVersion,
    RecommendationImpression,
    RecommendationOutcome,
    RecommendationRequest,
    Server,
    SyncState,
    Track,
    TrackEmbedding,
    TrainingRun,
    User,
    UserEmbedding,
)
from jellyfy_sr.db.session import session_scope
from jellyfy_sr.domain.feedback import ListeningEventType
from jellyfy_sr.domain.recommendation import BASELINE_MODEL_VERSION
from jellyfy_sr.jellyfin.media import inspect_media_roots
from jellyfy_sr.jellyfin.sync import LibraryCursor
from jellyfy_sr.embeddings.pipeline import JobCancelled
from jellyfy_sr.jobs.embeddings import run_embeddings
from jellyfy_sr.jobs.outcomes import run_outcomes
from jellyfy_sr.jobs.sync import run_sync
from jellyfy_sr.jobs.training import count_new_events
from jellyfy_sr.models.hybrid import get_scorer
from jellyfy_sr.models.registry import ModelRegistry
from jellyfy_sr.training.train import run_train

log = logging.getLogger(__name__)

COOKIE_NAME = "jellyfy_admin"
_SNAPSHOT_LOCK = threading.Lock()
_SNAPSHOT_CACHE: tuple[float, dict[str, Any]] | None = None
_SNAPSHOT_TTL_S = 4.0


def _iso(value: datetime | None) -> str | None:
    if value is None:
        return None
    if value.tzinfo is None:
        value = value.replace(tzinfo=timezone.utc)
    return value.astimezone(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _count(session: Session, model, **filters) -> int:
    stmt = select(func.count()).select_from(model)
    for key, expected in filters.items():
        stmt = stmt.where(getattr(model, key) == expected)
    return int(session.scalar(stmt) or 0)


def _is_test_server(jellyfin_server_id: str, name: str) -> bool:
    ident = (jellyfin_server_id or "").lower()
    prefixes = ("srv-", "rec-", "emb-", "fb-", "act-", "leak-", "ml-", "test-")
    if ident.startswith(prefixes):
        return True
    return name == "Home" and len(ident) != 32


def _pct(part: int, whole: int) -> float | None:
    if whole <= 0:
        return None
    return round(100.0 * part / whole, 1)


def invalidate_snapshot() -> None:
    global _SNAPSHOT_CACHE
    with _SNAPSHOT_LOCK:
        _SNAPSHOT_CACHE = None


def _with_live_job(snapshot: dict[str, Any]) -> dict[str, Any]:
    """Overlay in-memory job state so a cached snapshot still shows progress."""
    latest = JOBS.latest()
    busy = JOBS.busy()
    if latest == snapshot.get("latestJob") and busy == snapshot.get("busy"):
        return snapshot
    live = dict(snapshot)
    live["latestJob"] = latest
    live["busy"] = busy
    live["attention"] = diagnose(live)
    live["reading"] = reading(live)
    return live


def build_snapshot(session: Session, settings: Settings, *, scheduler=None, cached: bool = True) -> dict[str, Any]:
    global _SNAPSHOT_CACHE
    if cached:
        now = time.monotonic()
        with _SNAPSHOT_LOCK:
            hit = _SNAPSHOT_CACHE is not None and now - _SNAPSHOT_CACHE[0] < _SNAPSHOT_TTL_S
            cached_snap = _SNAPSHOT_CACHE[1] if hit else None
        if cached_snap is not None:
            return _with_live_job(cached_snap)
    snapshot = _build_snapshot(session, settings, scheduler=scheduler)
    with _SNAPSHOT_LOCK:
        _SNAPSHOT_CACHE = (time.monotonic(), snapshot)
    return _with_live_job(snapshot)


def _enum_value(value: object) -> str:
    raw = getattr(value, "value", value)
    return str(raw)


def _short_id(value: object) -> str | None:
    if value is None:
        return None
    text = str(value)
    return text[:8]


def _recent_listens(session: Session) -> list[dict[str, Any]]:
    rows = session.execute(
        select(RecommendationOutcome, RecommendationImpression, RecommendationRequest, Track)
        .join(RecommendationImpression, RecommendationImpression.id == RecommendationOutcome.impression_id)
        .join(RecommendationRequest, RecommendationRequest.id == RecommendationImpression.recommendation_request_id)
        .join(Track, Track.id == RecommendationImpression.track_id)
        .order_by(
            RecommendationOutcome.played.desc(),
            RecommendationOutcome.updated_at.desc(),
        )
        .limit(12)
    ).all()
    listens: list[dict[str, Any]] = []
    for outcome, _impression, request, track in rows:
        listens.append(
            {
                "track": track.title,
                "type": request.recommendation_type,
                "requestId": _short_id(request.id),
                "status": outcome.outcome_status,
                "played": bool(outcome.played),
                "skipped": bool(outcome.skipped),
                "completed": bool(outcome.completed),
                "playSeconds": round(float(outcome.play_seconds or 0), 1),
                "updatedAt": _iso(outcome.updated_at),
            }
        )
    return listens


def _recent_events(session: Session) -> list[dict[str, Any]]:
    rows = session.execute(
        select(ListeningEvent, Track.title)
        .join(Track, Track.id == ListeningEvent.track_id)
        .order_by(ListeningEvent.occurred_at.desc())
        .limit(16)
    ).all()
    events: list[dict[str, Any]] = []
    for event, title in rows:
        events.append(
            {
                "at": _iso(event.occurred_at),
                "type": _enum_value(event.event_type),
                "track": title,
                "positionMs": event.position_ms,
                "durationMs": event.duration_ms,
                "source": event.source,
                "requestId": _short_id(event.recommendation_request_id),
            }
        )
    return events


def _build_snapshot(session: Session, settings: Settings, *, scheduler=None) -> dict[str, Any]:
    scorer = get_scorer(settings)
    outcomes = {
        status: _count(session, RecommendationOutcome, outcome_status=status)
        for status in ("OBSERVING", "MATURE", "TRAINING_READY")
    }
    embedding_types = {
        kind: _count(session, TrackEmbedding, embedding_type=kind) for kind in ("audio", "metadata", "collaborative")
    }
    event_types = {kind.value: 0 for kind in ListeningEventType}
    for event_type, total in session.execute(
        select(ListeningEvent.event_type, func.count()).group_by(ListeningEvent.event_type)
    ):
        event_types[str(event_type)] = int(total)
    event_sources = {"jellyfy-mobile": 0, "jellyfin": 0}
    for source, total in session.execute(select(ListeningEvent.source, func.count()).group_by(ListeningEvent.source)):
        event_sources[str(source)] = int(total)
    tracks = _count(session, Track, available=True)
    tracks_with_recorded_path = int(
        session.scalar(
            select(func.count()).select_from(Track).where(Track.available.is_(True), Track.media_path.is_not(None))
        )
        or 0
    )
    source_col = Track.extra_metadata["sourcePath"].as_string()
    tracks_with_source = int(
        session.scalar(
            select(func.count()).select_from(Track).where(
                Track.available.is_(True),
                source_col.is_not(None),
                source_col != "",
            )
        )
        or 0
    )
    servers = list(session.scalars(select(Server)))
    test_servers = sum(1 for row in servers if _is_test_server(row.jellyfin_server_id, row.name))
    models = []
    for row in session.scalars(select(ModelVersion).order_by(ModelVersion.created_at.desc()).limit(12)):
        metrics = row.metrics or {}
        models.append(
            {
                "version": row.version,
                "status": row.status,
                "ndcg": metrics.get("ndcg_at_10"),
                "createdAt": _iso(row.created_at),
                "activatedAt": _iso(row.activated_at),
            }
        )
    last_run = session.scalar(select(TrainingRun).order_by(TrainingRun.started_at.desc()).limit(1))
    oldest_mature_shown = session.scalar(
        select(func.min(RecommendationImpression.shown_at))
        .join(RecommendationOutcome, RecommendationOutcome.impression_id == RecommendationImpression.id)
        .where(RecommendationOutcome.outcome_status == "MATURE")
    )
    last_event_at = session.scalar(select(func.max(ListeningEvent.occurred_at)))
    last_request_at = session.scalar(select(func.max(RecommendationRequest.requested_at)))
    hours_until_ready = None
    if oldest_mature_shown is not None:
        shown = oldest_mature_shown
        if shown.tzinfo is None:
            shown = shown.replace(tzinfo=timezone.utc)
        else:
            shown = shown.astimezone(timezone.utc)
        elapsed = (datetime.now(timezone.utc) - shown).total_seconds() / 3600.0
        hours_until_ready = round(max(0.0, float(settings.outcomes.training_ready_hours) - elapsed), 1)
    recent_rows = list(
        session.scalars(select(RecommendationRequest).order_by(RecommendationRequest.requested_at.desc()).limit(12))
    )
    impression_counts: dict[Any, int] = {}
    if recent_rows:
        ids = [row.id for row in recent_rows]
        for request_id, total in session.execute(
            select(RecommendationImpression.recommendation_request_id, func.count())
            .where(RecommendationImpression.recommendation_request_id.in_(ids))
            .group_by(RecommendationImpression.recommendation_request_id)
        ):
            impression_counts[request_id] = int(total)
    recent = [
        {
            "id": str(request.id),
            "type": request.recommendation_type,
            "modelVersion": request.model_version,
            "impressions": impression_counts.get(request.id, 0),
            "requestedAt": _iso(request.requested_at),
        }
        for request in recent_rows
    ]
    sync_rows = []
    for row in session.scalars(select(SyncState)):
        server = session.get(Server, row.server_id)
        if server and _is_test_server(server.jellyfin_server_id, server.name):
            continue
        cursor = LibraryCursor.load(row.library_sync_cursor)
        sync_rows.append(
            {
                "server": server.name if server else str(row.server_id),
                "test": False,
                "libraryAt": _iso(row.last_library_sync_at),
                "usersAt": _iso(row.last_user_sync_at),
                "playbackAt": _iso(row.last_playback_sync_at),
                "inProgress": bool(cursor and cursor.in_progress),
                "cursor": (
                    {"mode": cursor.mode, "stage": cursor.stage, "startIndex": cursor.start_index}
                    if cursor
                    else None
                ),
            }
        )
    media = inspect_media_roots(settings.media.paths)
    media["tracksWithSourcePath"] = tracks_with_source
    media["tracksWithRecordedPath"] = tracks_with_recorded_path
    media["tracksWithStalePath"] = 0
    media["sourcePrefixes"] = {}
    jobs = []
    if scheduler is not None:
        for job in scheduler.get_jobs():
            jobs.append({"id": job.id, "nextRun": _iso(job.next_run_time) if job.next_run_time else None})
    snapshot = {
        "health": {
            "database": "ok",
            "modelVersion": scorer.model_version if scorer else BASELINE_MODEL_VERSION,
            "jellyfinConfigured": bool(settings.jellyfin.api_token.strip()),
            "hybridLambda": settings.recommendation.hybrid_lambda,
        },
        "library": {
            "servers": len(servers),
            "testServers": test_servers,
            "users": _count(session, User),
            "artists": _count(session, Artist, available=True),
            "albums": _count(session, Album, available=True),
            "tracks": tracks,
            "tracksWithPath": tracks_with_recorded_path,
            "tracksWithRecordedPath": tracks_with_recorded_path,
            "tracksWithStalePath": 0,
            "pathCoveragePct": _pct(tracks_with_recorded_path, tracks),
        },
        "behavior": {
            "events": _count(session, ListeningEvent),
            "requests": _count(session, RecommendationRequest),
            "impressions": _count(session, RecommendationImpression),
            "outcomes": outcomes,
            "eventTypes": event_types,
            "eventSources": event_sources,
            "mobileEvents": int(event_sources.get("jellyfy-mobile") or 0),
            "skips": int(event_types.get("SKIP") or 0),
            "completes": int(event_types.get("PLAY_COMPLETE") or 0),
            "lastEventAt": _iso(last_event_at),
            "lastRequestAt": _iso(last_request_at),
        },
        "embeddings": {
            **embedding_types,
            "userTaste": _count(session, UserEmbedding, embedding_type="long_term_taste"),
            "metadataCoveragePct": _pct(embedding_types["metadata"], tracks),
            "audioCoveragePct": _pct(embedding_types["audio"], tracks_with_recorded_path or tracks),
        },
        "training": {
            "newEvents": count_new_events(session),
            "minimumNewEvents": settings.training.minimum_new_events,
            "trainingReadyHours": settings.outcomes.training_ready_hours,
            "oldestMatureShownAt": _iso(oldest_mature_shown),
            "hoursUntilTrainingReady": hours_until_ready,
            "lastStatus": last_run.status if last_run else None,
            "lastCompletedAt": _iso(last_run.completed_at) if last_run else None,
            "lastExamples": last_run.training_examples if last_run else None,
        },
        "media": media,
        "sync": sync_rows,
        "models": models,
        "recentRequests": recent,
        "recentListens": _recent_listens(session),
        "recentEvents": _recent_events(session),
        "scheduler": jobs,
        "latestJob": JOBS.latest(),
        "busy": JOBS.busy(),
    }
    snapshot["reading"] = reading(snapshot)
    attention = diagnose(snapshot)
    snapshot["attention"] = attention
    snapshot["primaryAction"] = next(
        (item["action"] for item in attention if item["severity"] == "action" and item.get("action")),
        None,
    )
    return snapshot


@dataclass
class ManualJob:
    id: str
    name: str
    status: str
    started_at: str
    finished_at: str | None = None
    result: dict[str, Any] | None = None
    error: str | None = None
    progress: dict[str, Any] | None = None
    cancel_requested: bool = False

    def as_dict(self) -> dict[str, Any]:
        return asdict(self)


class ManualJobRunner:
    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._busy = False
        self._current_id: str | None = None
        self._jobs: list[ManualJob] = []

    def reset(self) -> None:
        with self._lock:
            self._busy = False
            self._current_id = None
            self._jobs.clear()

    def latest(self) -> dict[str, Any] | None:
        with self._lock:
            return self._jobs[0].as_dict() if self._jobs else None

    def busy(self) -> bool:
        with self._lock:
            return self._busy

    def get(self, job_id: str) -> ManualJob | None:
        with self._lock:
            for job in self._jobs:
                if job.id == job_id:
                    return job
        return None

    def cancel(self, job_id: str) -> ManualJob:
        with self._lock:
            job = None
            for item in self._jobs:
                if item.id == job_id:
                    job = item
                    break
            if job is None:
                raise KeyError(job_id)
            job.cancel_requested = True
            if job.status == "running":
                job.status = "cancelled"
                job.error = "stopped from admin"
                job.finished_at = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
                if self._current_id == job.id:
                    self._busy = False
                    self._current_id = None
        invalidate_snapshot()
        return job

    def start(self, name: str, worker: Callable[..., dict[str, Any]]) -> ManualJob:
        invalidate_snapshot()
        with self._lock:
            if self._busy:
                raise RuntimeError("another job is already running")
            job = ManualJob(
                id=str(uuid.uuid4()),
                name=name,
                status="running",
                started_at=datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            )
            self._busy = True
            self._current_id = job.id
            self._jobs.insert(0, job)
            self._jobs[:] = self._jobs[:20]
        thread = threading.Thread(target=self._run, args=(job, worker), daemon=True)
        thread.start()
        return job

    def _run(self, job: ManualJob, worker: Callable[..., dict[str, Any]]) -> None:
        try:
            result = worker(job)
            if job.status == "cancelled" or job.cancel_requested:
                job.status = "cancelled"
                job.result = result
            else:
                job.result = result
                job.status = "ok"
        except JobCancelled:
            job.status = "cancelled"
            job.error = job.error or "stopped from admin"
        except Exception as exc:
            if job.status == "cancelled" or job.cancel_requested:
                job.status = "cancelled"
                job.error = job.error or "stopped from admin"
            else:
                log.exception("Admin job %s failed", job.name)
                job.status = "error"
                job.error = str(exc)
        finally:
            if not job.finished_at:
                job.finished_at = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
            with self._lock:
                if self._current_id == job.id:
                    self._busy = False
                    self._current_id = None
            invalidate_snapshot()


JOBS = ManualJobRunner()


def run_sync_job(*, full: bool) -> dict[str, Any]:
    report = run_sync(full=full)
    if report is None:
        return {"skipped": True, "message": "Jellyfin API token is not configured"}
    return asdict(report)


def run_outcomes_job() -> dict[str, Any]:
    return {"updated": run_outcomes()}


def run_embeddings_job(job: ManualJob | None = None, *, full: bool = False, audio: bool = True, limit: int | None = None) -> dict[str, Any]:
    def on_progress(update: dict[str, Any]) -> None:
        if job is None:
            return
        current = dict(job.progress or {})
        current.update(update)
        job.progress = current

    def should_stop() -> bool:
        return bool(job and job.cancel_requested)

    report = run_embeddings(
        full=full,
        audio=audio,
        limit=limit,
        on_progress=on_progress,
        should_stop=should_stop,
    )
    return asdict(report)


def run_train_job(*, promote: bool, dry_run: bool) -> dict[str, Any]:
    report = run_train(promote=promote, dry_run=dry_run, sync=False)
    return asdict(report)


def promote_model(version: str, *, force: bool) -> dict[str, Any]:
    settings = get_settings()
    with session_scope() as session:
        result = ModelRegistry(session, settings).promote(version, force=force)
    from jellyfy_sr.models.hybrid import reset_scorer_cache

    reset_scorer_cache()
    return asdict(result)


def rollback_model() -> dict[str, Any]:
    settings = get_settings()
    with session_scope() as session:
        result = ModelRegistry(session, settings).rollback()
    from jellyfy_sr.models.hybrid import reset_scorer_cache

    reset_scorer_cache()
    return asdict(result)
