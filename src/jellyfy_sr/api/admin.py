"""Admin token gate, dashboard page, and operator APIs."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from fastapi import APIRouter, Cookie, Depends, Header, HTTPException, Request
from fastapi.responses import HTMLResponse, JSONResponse
from pydantic import BaseModel, Field
from sqlalchemy.orm import Session

from jellyfy_sr.api.dashboard import (
    COOKIE_NAME,
    JOBS,
    build_snapshot,
    promote_model,
    rollback_model,
    run_embeddings_job,
    run_outcomes_job,
    run_sync_job,
    run_train_job,
)
from jellyfy_sr.api.deps import get_db
from jellyfy_sr.config import get_settings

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
    return build_snapshot(session, get_settings(), scheduler=scheduler)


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
def admin_promote(body: PromoteBody, _: None = Depends(require_admin)) -> dict[str, Any]:
    try:
        return promote_model(body.version, force=body.force)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@router.post("/admin/api/rollback")
def admin_rollback(_: None = Depends(require_admin)) -> dict[str, Any]:
    return rollback_model()
