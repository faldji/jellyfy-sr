"""Unversioned health endpoint."""

from __future__ import annotations

from fastapi import APIRouter
from fastapi.responses import JSONResponse
from sqlalchemy import text

from jellyfy_sr.config import get_settings
from jellyfy_sr.db.session import get_engine
from jellyfy_sr.domain.recommendation import BASELINE_MODEL_VERSION
from jellyfy_sr.models.hybrid import get_scorer

router = APIRouter()


@router.get("/health")
def health() -> JSONResponse:
    database = "ok"
    try:
        with get_engine().connect() as connection:
            connection.execute(text("SELECT 1"))
    except Exception:
        database = "unavailable"

    scorer = get_scorer(get_settings())
    model_version = scorer.model_version if scorer is not None else BASELINE_MODEL_VERSION
    status_code = 200 if database == "ok" else 503
    status = "ok" if database == "ok" else "error"
    return JSONResponse(
        {"status": status, "database": database, "modelVersion": model_version},
        status_code=status_code,
    )
