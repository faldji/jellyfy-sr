"""FastAPI application entrypoint."""

from __future__ import annotations

from contextlib import asynccontextmanager

import uvicorn
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from jellyfy_sr import __version__
from jellyfy_sr.api import events, health, radio, recommendations
from jellyfy_sr.api.admin import router as admin_router
from jellyfy_sr.config import get_settings


@asynccontextmanager
async def lifespan(_application: FastAPI):
    from jellyfy_sr.jobs.scheduler import start_scheduler

    scheduler = start_scheduler()
    _application.state.scheduler = scheduler
    try:
        yield
    finally:
        if scheduler is not None:
            scheduler.shutdown(wait=False)


def create_app() -> FastAPI:
    application = FastAPI(
        title="Jellyfy SR",
        version=__version__,
        description="Local recommendation intelligence beside Jellyfin",
        lifespan=lifespan,
    )
    application.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )
    application.include_router(health.router)
    application.include_router(admin_router)
    application.include_router(events.router)
    application.include_router(recommendations.router)
    application.include_router(radio.router)
    return application


app = create_app()


def run() -> None:
    settings = get_settings()
    uvicorn.run(
        "jellyfy_sr.main:app",
        host=settings.server.host,
        port=settings.server.port,
    )
