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


def test_cancel_waits_for_worker_to_stop_before_unlocking(monkeypatch) -> None:
    import threading
    import time

    from jellyfy_sr.api.dashboard import JOBS
    from jellyfy_sr.embeddings.pipeline import JobCancelled

    JOBS.reset()
    started = threading.Event()
    release = threading.Event()

    def worker(job):
        started.set()
        assert release.wait(5)
        assert job.cancel_requested
        raise JobCancelled("cancelled")

    job = JOBS.start("embeddings", worker)
    assert started.wait(2)
    try:
        client = _client(monkeypatch, "secret-admin")
        response = client.post(f"/admin/api/jobs/{job.id}/cancel", headers={"X-Admin-Token": "secret-admin"})
        assert response.status_code == 200
        assert response.json()["status"] == "running"
        assert response.json()["cancel_requested"] is True
        assert JOBS.busy() is True
        with pytest.raises(RuntimeError, match="another job"):
            JOBS.start("sync", lambda _job: {"ok": True})
        release.set()
        deadline = time.monotonic() + 5
        while JOBS.busy() and time.monotonic() < deadline:
            time.sleep(0.01)
        assert not JOBS.busy()
        assert JOBS.get(job.id).status == "cancelled"
    finally:
        release.set()


def test_cancel_rejects_non_cancellable_jobs(monkeypatch) -> None:
    import threading
    import time

    from jellyfy_sr.api.dashboard import JOBS

    JOBS.reset()
    release = threading.Event()
    job = JOBS.start("sync", lambda _job: {"finished": release.wait(5)})
    try:
        client = _client(monkeypatch, "secret-admin")
        response = client.post(f"/admin/api/jobs/{job.id}/cancel", headers={"X-Admin-Token": "secret-admin"})
        assert response.status_code == 409
        assert JOBS.busy()
        release.set()
        deadline = time.monotonic() + 5
        while JOBS.busy() and time.monotonic() < deadline:
            time.sleep(0.01)
        assert not JOBS.busy()
        assert JOBS.get(job.id).status == "ok"
    finally:
        release.set()


def test_cancel_requested_after_last_checkpoint_does_not_report_cancelled() -> None:
    import threading
    import time

    from jellyfy_sr.api.dashboard import ManualJobRunner

    runner = ManualJobRunner()
    release = threading.Event()
    job = runner.start("embeddings", lambda _job: {"finished": release.wait(5)})
    try:
        runner.cancel(job.id)
        release.set()
        deadline = time.monotonic() + 5
        while runner.busy() and time.monotonic() < deadline:
            time.sleep(0.01)
        assert not runner.busy()
        assert runner.get(job.id).status == "ok"
    finally:
        release.set()


def test_failed_audio_embeddings_are_reported_as_job_error(monkeypatch) -> None:
    from jellyfy_sr.api import dashboard
    from jellyfy_sr.embeddings.pipeline import EmbeddingReport

    report = EmbeddingReport(audio_failed=1, errors=["incomplete audio"])
    monkeypatch.setattr(dashboard, "run_embeddings", lambda **_kwargs: report)
    with pytest.raises(RuntimeError, match="incomplete audio"):
        dashboard.run_embeddings_job()


def test_refused_promotion_returns_409_with_result(monkeypatch) -> None:
    result = {"promoted": False, "version": "v", "reason": "invalid model bundle"}
    monkeypatch.setattr("jellyfy_sr.api.admin.promote_model", lambda *_args, **_kwargs: result)
    client = _client(monkeypatch)

    response = client.post(
        "/admin/api/promote",
        json={"version": "v"},
        headers={"X-Admin-Token": "secret-admin"},
    )

    assert response.status_code == 409
    assert response.json() == result


def test_status_requires_admin_token(monkeypatch) -> None:
    monkeypatch.setenv(
        "JELLYFY_DATABASE__URL",
        "postgresql+psycopg://jellyfy:jellyfy@127.0.0.1:1/jellyfy_sr",
    )
    client = _client(monkeypatch, "secret-admin")
    assert client.get("/admin/api/status").status_code == 403
    client = TestClient(create_app(), raise_server_exceptions=False)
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


@pytest.mark.integration
def test_snapshot_includes_sync_for_previously_misclassified_server() -> None:
    from uuid import uuid4

    from sqlalchemy import create_engine
    from sqlalchemy.orm import Session

    from jellyfy_sr.api.dashboard import build_snapshot
    from jellyfy_sr.config import Settings
    from jellyfy_sr.db.models import SyncState
    from jellyfy_sr.db.repositories import LibraryRepository

    engine = create_engine(require_database())
    try:
        with Session(engine) as session:
            suffix = uuid4().hex
            server = LibraryRepository(session).upsert_server(f"srv-{suffix}", f"Home-{suffix}")
            session.add(SyncState(server_id=server.id))
            session.flush()
            snapshot = build_snapshot(session, Settings(), cached=False)
            assert any(row["server"] == f"Home-{suffix}" for row in snapshot["sync"])
            assert "testServers" not in snapshot["library"]
            session.rollback()
    finally:
        engine.dispose()
