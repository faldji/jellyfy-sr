from __future__ import annotations

import pytest
from fastapi.testclient import TestClient

from jellyfy_sr.config import reset_settings_cache
from jellyfy_sr.db.session import reset_engine
from jellyfy_sr.main import create_app
from tests.conftest import require_database


def _client(monkeypatch, token: str | None = "secret-admin") -> TestClient:
    if token is None:
        monkeypatch.delenv("JELLYFY_ADMIN__TOKEN", raising=False)
        monkeypatch.setenv("JELLYFY_ADMIN__TOKEN", "")
    else:
        monkeypatch.setenv("JELLYFY_ADMIN__TOKEN", token)
    reset_settings_cache()
    reset_engine()
    return TestClient(create_app())


def test_admin_page_is_public_html() -> None:
    client = TestClient(create_app())
    response = client.get("/admin")
    assert response.status_code == 200
    assert "Jellyfy SR" in response.text
    assert "Needs attention" in response.text
    assert "Event types" in response.text
    assert "Media mount" in response.text
    assert "Stop running job" in response.text
    assert "/admin/api/jobs/" in response.text
    assert "text/html" in response.headers["content-type"]


def test_cancel_unknown_job_is_404(monkeypatch) -> None:
    from jellyfy_sr.api.dashboard import JOBS

    JOBS.reset()
    client = _client(monkeypatch, "secret-admin")
    response = client.post("/admin/api/jobs/missing/cancel", headers={"X-Admin-Token": "secret-admin"})
    assert response.status_code == 404


def test_cancel_running_job_unlocks_runner(monkeypatch) -> None:
    import threading

    from jellyfy_sr.api.dashboard import JOBS
    from jellyfy_sr.embeddings.pipeline import JobCancelled

    JOBS.reset()
    started = threading.Event()

    def worker(job):
        started.set()
        while not job.cancel_requested:
            started.wait(0.05)
        raise JobCancelled("cancelled")

    job = JOBS.start("embeddings", worker)
    assert started.wait(2)
    client = _client(monkeypatch, "secret-admin")
    response = client.post(f"/admin/api/jobs/{job.id}/cancel", headers={"X-Admin-Token": "secret-admin"})
    assert response.status_code == 200
    body = response.json()
    assert body["status"] == "cancelled"
    assert JOBS.busy() is False
    next_job = JOBS.start("sync", lambda _job: {"ok": True})
    assert next_job.name == "sync"
    JOBS.reset()


def test_status_requires_admin_token(monkeypatch) -> None:
    client = _client(monkeypatch, "secret-admin")
    assert client.get("/admin/api/status").status_code == 403
    allowed = client.get("/admin/api/status", headers={"X-Admin-Token": "secret-admin"})
    # DB may be down in unit mode; auth must pass first.
    assert allowed.status_code in {200, 500}


def test_login_sets_cookie_and_rejects_bad_token(monkeypatch) -> None:
    client = _client(monkeypatch, "secret-admin")
    denied = client.post("/admin/api/login", json={"token": "nope"})
    assert denied.status_code == 403
    ok = client.post("/admin/api/login", json={"token": "secret-admin"})
    assert ok.status_code == 200
    assert "jellyfy_admin" in ok.cookies


def test_unconfigured_admin_cannot_login(monkeypatch) -> None:
    client = _client(monkeypatch, None)
    assert client.get("/admin/api/configured").json()["configured"] is False
    assert client.post("/admin/api/login", json={"token": "anything"}).status_code == 403


@pytest.mark.integration
def test_status_snapshot_with_database(monkeypatch) -> None:
    require_database()
    client = _client(monkeypatch, "secret-admin")
    response = client.get("/admin/api/status", headers={"X-Admin-Token": "secret-admin"})
    assert response.status_code == 200
    body = response.json()
    assert "library" in body and "tracks" in body["library"]
    assert "tracksWithPath" in body["library"]
    assert "behavior" in body
    assert "health" in body
    assert "modelVersion" in body["health"]
    assert isinstance(body["attention"], list)
    assert body["attention"]
    assert "code" in body["attention"][0]
    assert "reading" in body
    assert "serving" in body["reading"]
