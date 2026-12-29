"""Admin token gate, dashboard page, and operator APIs."""

from __future__ import annotations

import uuid
from pathlib import Path
from typing import Any, Literal

from fastapi import APIRouter, Cookie, Depends, Header, HTTPException, Query, Request
from fastapi.responses import HTMLResponse, JSONResponse
from pydantic import BaseModel, Field, ValidationError
from sqlalchemy import select
from sqlalchemy.orm import Session

from jellyfy_sr.api.dashboard import (
    COOKIE_NAME,
    JOBS,
    build_snapshot,
    invalidate_snapshot,
    promote_model,
    rollback_model,
    run_embeddings_job,
    run_outcomes_job,
    run_sync_job,
    run_train_job,
)
from jellyfy_sr.api.deps import get_db
from jellyfy_sr.config import get_settings
from jellyfy_sr.db.models import Album, Artist, Track, User
from jellyfy_sr.domain.recommendation import RecommendationType
from jellyfy_sr.recommend.service import RecommendService
from jellyfy_sr.runtime_settings import (
    RankingWeights,
    apply_ranking,
    clear_ranking,
    ranking_values,
    save_ranking,
    settings_for_session,
)

router = APIRouter()
_PAGE = Path(__file__).with_name("admin.html")


def require_admin(
    x_admin_token: str | None = Header(default=None, alias="X-Admin-Token"),
    jellyfy_admin: str | None = Cookie(default=None, alias=COOKIE_NAME),
) -> None:
    expected = get_settings().admin.token.strip()
    if not expected:
        raise HTTPException(status_code=403, detail="admin endpoint is not configured")
    provided = (x_admin_token or jellyfy_admin or "").strip()
    if not provided or provided != expected:
        raise HTTPException(status_code=403, detail="admin authorization required")


class TokenBody(BaseModel):
    token: str = Field(min_length=1)


class SyncBody(BaseModel):
    full: bool = False


class EmbeddingsBody(BaseModel):
    full: bool = False
    audio: bool = True
    limit: int | None = Field(default=None, ge=1, le=500)


class TrainBody(BaseModel):
    promote: bool = False
    dryRun: bool = False


class PromoteBody(BaseModel):
    version: str = Field(min_length=1)
    force: bool = False


class PlaygroundBody(BaseModel):
    userId: uuid.UUID
    surface: RecommendationType
    seedId: str | None = None
    query: str | None = None
    limit: int = Field(default=20, ge=1, le=50)
    weights: RankingWeights | None = None


_TRACK_SEEDED = (RecommendationType.TRACK_RADIO, RecommendationType.NEXT)


@router.get("/admin", response_class=HTMLResponse)
def admin_page() -> HTMLResponse:
    return HTMLResponse(_PAGE.read_text(encoding="utf-8"))


@router.get("/admin/api/configured")
def admin_configured() -> dict[str, bool]:
    return {"configured": bool(get_settings().admin.token.strip())}


@router.post("/admin/api/login")
def admin_login(body: TokenBody) -> JSONResponse:
    expected = get_settings().admin.token.strip()
    if not expected:
        raise HTTPException(status_code=403, detail="admin endpoint is not configured")
    if body.token.strip() != expected:
        raise HTTPException(status_code=403, detail="admin authorization required")
    response = JSONResponse({"ok": True})
    response.set_cookie(
        COOKIE_NAME,
        body.token.strip(),
        httponly=True,
        samesite="lax",
        max_age=7 * 24 * 3600,
        path="/admin",
    )
    return response


@router.post("/admin/api/logout")
def admin_logout() -> JSONResponse:
    response = JSONResponse({"ok": True})
    response.delete_cookie(COOKIE_NAME, path="/admin")
    return response


@router.get("/admin/api/status")
def admin_status(request: Request, session: Session = Depends(get_db), _: None = Depends(require_admin)) -> dict[str, Any]:
    scheduler = getattr(request.app.state, "scheduler", None)
    return build_snapshot(
        session,
        settings_for_session(session, get_settings()),
        scheduler=scheduler,
    )


@router.get("/admin/api/ranking")
def admin_ranking(session: Session = Depends(get_db), _: None = Depends(require_admin)) -> dict[str, Any]:
    return _ranking_payload(session)


@router.put("/admin/api/ranking")
def admin_save_ranking(
    body: RankingWeights,
    session: Session = Depends(get_db),
    _: None = Depends(require_admin),
) -> dict[str, Any]:
    try:
        save_ranking(session, body, get_settings())
    except ValidationError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    session.commit()
    invalidate_snapshot()
    return _ranking_payload(session)


@router.delete("/admin/api/ranking")
def admin_reset_ranking(session: Session = Depends(get_db), _: None = Depends(require_admin)) -> dict[str, Any]:
    clear_ranking(session)
    session.commit()
    invalidate_snapshot()
    return _ranking_payload(session)


def _ranking_payload(session: Session) -> dict[str, Any]:
    effective = ranking_values(settings_for_session(session, get_settings()))
    defaults = ranking_values(get_settings())
    return {"weights": effective, "defaults": defaults, "overridden": effective != defaults}


@router.get("/admin/api/users")
def admin_users(session: Session = Depends(get_db), _: None = Depends(require_admin)) -> list[dict[str, str]]:
    rows = session.scalars(select(User).where(User.available.is_(True)).order_by(User.name))
    return [{"id": str(row.id), "name": row.name} for row in rows]


@router.get("/admin/api/seeds")
def admin_seeds(
    kind: Literal["track", "artist", "album"],
    q: str = Query(min_length=1, max_length=100),
    userId: uuid.UUID = Query(),
    session: Session = Depends(get_db),
    _: None = Depends(require_admin),
) -> list[dict[str, str]]:
    user = _playground_user(session, userId)
    model = {"track": Track, "artist": Artist, "album": Album}[kind]
    label = Track.title if kind == "track" else model.name
    pattern = "%" + q.replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_") + "%"
    rows = session.scalars(
        select(model)
        .where(model.server_id == user.server_id, model.available.is_(True), label.ilike(pattern, escape="\\"))
        .order_by(label)
        .limit(20)
    )
    return [{"id": row.jellyfin_id, "label": row.title if kind == "track" else row.name} for row in rows]


@router.post("/admin/api/playground")
def admin_playground(
    body: PlaygroundBody,
    session: Session = Depends(get_db),
    _: None = Depends(require_admin),
) -> dict[str, Any]:
    """Run a surface live. Nothing is recorded, so it never counts as history or fatigue."""
    user = _playground_user(session, body.userId)
    settings = settings_for_session(session, get_settings())
    if body.weights is not None:
        try:
            settings = apply_ranking(settings, body.weights)
        except ValidationError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc
    try:
        result = RecommendService(session, settings).recommend(
            user,
            body.surface,
            limit=body.limit,
            query=body.query,
            seed_track_jellyfin_id=body.seedId if body.surface in _TRACK_SEEDED else None,
            current_track_jellyfin_id=body.seedId if body.surface is RecommendationType.NEXT else None,
            seed_artist_jellyfin_id=body.seedId if body.surface is RecommendationType.ARTIST_RADIO else None,
            seed_album_jellyfin_id=body.seedId if body.surface is RecommendationType.ALBUM_RADIO else None,
            record=False,
        )
    finally:
        session.rollback()
    return {"modelVersion": result.model_version, "items": result.debug}


def _playground_user(session: Session, user_id: uuid.UUID) -> User:
    user = session.get(User, user_id)
    if user is None:
        raise HTTPException(status_code=404, detail="unknown user")
    return user


@router.get("/admin/api/jobs/{job_id}")
def admin_job(job_id: str, _: None = Depends(require_admin)) -> dict[str, Any]:
    job = JOBS.get(job_id)
    if job is None:
        raise HTTPException(status_code=404, detail="unknown job")
    return job.as_dict()


@router.post("/admin/api/jobs/{job_id}/cancel")
def admin_cancel_job(job_id: str, _: None = Depends(require_admin)) -> dict[str, Any]:
    try:
        job = JOBS.cancel(job_id)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail="unknown job") from exc
    except ValueError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    return job.as_dict()


@router.post("/admin/api/sync")
def admin_sync(body: SyncBody, _: None = Depends(require_admin)) -> dict[str, Any]:
    try:
        job = JOBS.start("sync", lambda _job: run_sync_job(full=body.full))
    except RuntimeError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    return job.as_dict()


@router.post("/admin/api/outcomes")
def admin_outcomes(_: None = Depends(require_admin)) -> dict[str, Any]:
    try:
        job = JOBS.start("outcomes", lambda _job: run_outcomes_job())
    except RuntimeError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    return job.as_dict()


@router.post("/admin/api/embeddings")
def admin_embeddings(body: EmbeddingsBody, _: None = Depends(require_admin)) -> dict[str, Any]:
    try:
        job = JOBS.start(
            "embeddings",
            lambda running: run_embeddings_job(running, full=body.full, audio=body.audio, limit=body.limit),
        )
    except RuntimeError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    return job.as_dict()


@router.post("/admin/api/train")
def admin_train(body: TrainBody, _: None = Depends(require_admin)) -> dict[str, Any]:
    try:
        job = JOBS.start("train", lambda _job: run_train_job(promote=body.promote, dry_run=body.dryRun))
    except RuntimeError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    return job.as_dict()


@router.post("/admin/api/promote")
def admin_promote(body: PromoteBody, _: None = Depends(require_admin)) -> Any:
    try:
        return _activation_response(promote_model(body.version, force=body.force))
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@router.post("/admin/api/rollback")
def admin_rollback(_: None = Depends(require_admin)) -> Any:
    return _activation_response(rollback_model())


def _activation_response(result: dict[str, Any]) -> JSONResponse:
    return JSONResponse(result, status_code=200 if result["promoted"] else 409)
