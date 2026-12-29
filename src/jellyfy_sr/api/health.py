"""Unversioned health endpoint."""

from __future__ import annotations

from fastapi import APIRouter
from fastapi.responses import JSONResponse
from sqlalchemy import text
from sqlalchemy.exc import SQLAlchemyError

from jellyfy_sr.config import get_settings
from jellyfy_sr.db.session import session_scope
from jellyfy_sr.domain.recommendation import BASELINE_MODEL_VERSION
from jellyfy_sr.models.hybrid import get_scorer
from jellyfy_sr.models.registry import active_model

router = APIRouter()


@router.get("/health")
def health() -> JSONResponse:
    database = "ok"
    model_version = BASELINE_MODEL_VERSION
    active_version: str | None = None
    model_status = "baseline"
    try:
        with session_scope() as session:
            session.execute(text("SELECT 1"))
            scorer = get_scorer(get_settings(), session)
            row = active_model(session)
            active_version = row.version if row is not None else None
            if scorer is not None:
                model_version = scorer.model_version
                model_status = "ok"
            elif row is not None:
                model_status = "degraded"
    except SQLAlchemyError:
        database = "unavailable"
    status_code = 200 if database == "ok" else 503
    status = "ok" if database == "ok" else "error"
    return JSONResponse(
        {
            "status": status,
            "database": database,
            "modelVersion": model_version,
            "activeModelVersion": active_version,
            "modelStatus": model_status,
        },
        status_code=status_code,
    )
