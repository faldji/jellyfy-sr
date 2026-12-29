from __future__ import annotations

import pytest
from fastapi.testclient import TestClient

from jellyfy_sr.config import reset_settings_cache
from jellyfy_sr.db.session import reset_engine
from jellyfy_sr.main import create_app
from tests.conftest import require_database


def test_health_reports_unavailable_database(monkeypatch) -> None:
    monkeypatch.setenv(
        "JELLYFY_DATABASE__URL",
        "postgresql+psycopg://jellyfy:jellyfy@127.0.0.1:1/jellyfy_sr",
    )
    reset_settings_cache()
    reset_engine()

    client = TestClient(create_app())
    response = client.get("/health")

    assert response.status_code == 503
    body = response.json()
    assert body["status"] == "error"
    assert body["database"] == "unavailable"


@pytest.mark.integration
def test_health_ok_when_database_is_up() -> None:
    require_database()
    reset_settings_cache()
    reset_engine()

    response = TestClient(create_app()).get("/health")
    assert response.status_code == 200
    body = response.json()
    assert body["status"] == "ok"
    assert body["database"] == "ok"
    assert "modelVersion" in body


@pytest.mark.integration
def test_health_reports_degraded_when_active_model_cannot_load(monkeypatch) -> None:
    require_database()
    reset_settings_cache()
    reset_engine()
    row = type("Row", (), {"version": "broken"})()
    monkeypatch.setattr("jellyfy_sr.api.health.active_model", lambda _session: row)
    monkeypatch.setattr("jellyfy_sr.api.health.get_scorer", lambda _settings, _session: None)

    body = TestClient(create_app()).get("/health").json()

    assert body["activeModelVersion"] == "broken"
    assert body["modelStatus"] == "degraded"
