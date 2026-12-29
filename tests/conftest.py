from __future__ import annotations

import os

import pytest

from jellyfy_sr.config import reset_settings_cache
from jellyfy_sr.db.session import reset_engine
from jellyfy_sr.models.hybrid import reset_scorer_cache


@pytest.fixture(autouse=True)
def _reset_runtime_caches() -> None:
    reset_settings_cache()
    reset_engine()
    reset_scorer_cache()
    yield
    reset_settings_cache()
    reset_engine()
    reset_scorer_cache()


def database_url() -> str | None:
    return os.environ.get("JELLYFY_DATABASE__URL") or os.environ.get("DATABASE_URL")


def require_database() -> str:
    url = database_url()
    if not url:
        pytest.skip("JELLYFY_DATABASE__URL is not set")
    return url
