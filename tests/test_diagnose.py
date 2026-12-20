from __future__ import annotations

from datetime import datetime, timezone

from jellyfy_sr.api.dashboard import _is_test_server
from jellyfy_sr.api.diagnose import diagnose, reading

NOW = datetime(2026, 8, 14, 12, 0, tzinfo=timezone.utc)


def _snapshot(**overrides) -> dict:
    data = {
        "health": {
            "database": "ok",
            "modelVersion": "baseline-v0.1",
            "jellyfinConfigured": True,
            "hybridLambda": 0.7,
        },
        "library": {
            "servers": 1,
            "testServers": 0,
            "users": 1,
            "artists": 10,
            "albums": 10,
            "tracks": 100,
            "tracksWithPath": 100,
            "pathCoveragePct": 100.0,
        },
        "behavior": {
            "events": 50,
            "requests": 10,
            "impressions": 80,
            "outcomes": {"OBSERVING": 4, "MATURE": 6, "TRAINING_READY": 0},
            "eventTypes": {"PLAY_START": 40, "SKIP": 5, "PLAY_COMPLETE": 5},
            "eventSources": {"jellyfy-mobile": 50},
            "mobileEvents": 50,
            "skips": 5,
            "completes": 5,
            "lastEventAt": "2026-08-14T11:00:00Z",
            "lastRequestAt": "2026-08-14T11:00:00Z",
        },
        "embeddings": {
            "audio": 100,
            "metadata": 100,
            "collaborative": 80,
            "userTaste": 1,
            "metadataCoveragePct": 100.0,
            "audioCoveragePct": 100.0,
        },
        "training": {
            "newEvents": 50,
            "minimumNewEvents": 500,
            "trainingReadyHours": 24,
            "oldestMatureShownAt": "2026-08-14T00:00:00Z",
            "hoursUntilTrainingReady": 12.0,
            "lastStatus": None,
        },
        "sync": [{"server": "Home", "libraryAt": "2026-08-14T11:30:00Z", "playbackAt": "2026-08-14T11:30:00Z"}],
        "models": [],
        "latestJob": None,
    }
    for key, value in overrides.items():
        if isinstance(value, dict) and isinstance(data.get(key), dict):
            merged = dict(data[key])
            merged.update(value)
            data[key] = merged
        else:
            data[key] = value
    return data


def _codes(snapshot, **kwargs) -> list[str]:
    return [item["code"] for item in diagnose(snapshot, now=NOW, **kwargs)]


def test_same_snapshot_is_deterministic() -> None:
    snap = _snapshot()
    first = diagnose(snap, now=NOW)
    second = diagnose(snap, now=NOW)
    assert first == second
    assert reading(snap, now=NOW) == reading(snap, now=NOW)


def test_running_job_includes_progress_and_stop_guidance() -> None:
    items = diagnose(
        _snapshot(
            latestJob={
                "name": "embeddings",
                "status": "running",
                "started_at": "2026-08-15T10:00:00Z",
                "progress": {
                    "phase": "audio",
                    "message": "resolving Zoo",
                    "done": 3,
                    "total": 40,
                    "scanned": 12,
                    "skipped": 240,
                },
            }
        ),
        now=NOW,
    )
    running = items[0]
    assert running["code"] == "job_running"
    assert "resolving Zoo" in running["detail"]
    assert "240" in running["detail"]
    assert "Stop" in running["next"]


def test_cancelled_job_is_watch_not_do_now() -> None:
    items = diagnose(
        _snapshot(latestJob={"name": "embeddings", "status": "cancelled", "error": "stopped from admin"}),
        now=NOW,
    )
    assert items[0]["code"] == "last_job_cancelled"
    assert items[0]["severity"] == "watch"
    assert items[0]["action"] == "embed"


def test_running_embeddings_is_not_a_do_now_action() -> None:
    items = diagnose(
        _snapshot(
            library={"tracks": 40, "tracksWithPath": 8, "testServers": 0, "servers": 1},
            embeddings={"audio": 0, "metadata": 40, "collaborative": 10, "userTaste": 1},
            latestJob={"name": "embeddings", "status": "running", "started_at": "2026-08-15T10:00:00Z"},
        ),
        now=NOW,
    )
    assert items[0]["code"] == "job_running"
    assert items[0]["severity"] == "running"
    assert items[0].get("action") in {None, ""}
    audio = next(item for item in items if item["code"] == "audio_pending")
    assert audio["severity"] == "running"
    assert audio.get("action") in {None, ""}
    assert not any(item["severity"] == "action" and item.get("action") == "embed" for item in items)


def test_failed_job_is_the_first_action() -> None:
    items = diagnose(
        _snapshot(latestJob={"name": "embeddings", "status": "error", "error": "disk full"}),
        now=NOW,
    )
    assert items[0]["code"] == "last_job_failed"
    assert items[0]["severity"] == "action"
    assert items[0]["action"] == "embed"
    assert "disk full" in items[0]["detail"]


def test_empty_library_asks_for_sync() -> None:
    items = diagnose(
        _snapshot(library={"tracks": 0, "tracksWithPath": 0, "testServers": 0, "servers": 1}),
        now=NOW,
    )
    assert items[0]["code"] == "empty_library"
    assert items[0]["action"] == "sync"


def test_missing_token_before_empty_library() -> None:
    codes = _codes(
        _snapshot(
            health={"jellyfinConfigured": False, "modelVersion": "baseline-v0.1"},
            library={"tracks": 0, "tracksWithPath": 0, "testServers": 0, "servers": 0},
        )
    )
    assert codes[0] == "no_jellyfin_token"


def test_audio_pending_when_paths_exist() -> None:
    items = diagnose(
        _snapshot(
            library={"tracks": 40, "tracksWithPath": 8, "testServers": 0, "servers": 1},
            embeddings={"audio": 0, "metadata": 40, "collaborative": 10, "userTaste": 1},
        ),
        now=NOW,
    )
    codes = [item["code"] for item in items]
    assert "audio_pending" in codes
    assert "no_audio_files" not in codes
    audio = next(item for item in items if item["code"] == "audio_pending")
    assert audio["action"] == "embed"
    assert "0/8" in audio["detail"]


def test_no_audio_files_when_paths_are_missing() -> None:
    codes = _codes(
        _snapshot(
            library={"tracks": 40, "tracksWithPath": 0, "testServers": 0, "servers": 1},
            embeddings={"audio": 0, "metadata": 40, "collaborative": 10, "userTaste": 1},
        )
    )
    assert "no_audio_files" in codes
    assert "audio_pending" not in codes


def test_outcomes_overdue_when_window_has_passed() -> None:
    items = diagnose(
        _snapshot(training={"hoursUntilTrainingReady": 0, "trainingReadyHours": 24, "newEvents": 50, "minimumNewEvents": 500}),
        now=NOW,
    )
    overdue = next(item for item in items if item["code"] == "outcomes_overdue")
    assert overdue["severity"] == "action"
    assert overdue["action"] == "outcomes"
    assert "waiting_training_ready" not in [item["code"] for item in items]


def test_waiting_training_ready_includes_remaining_hours() -> None:
    items = diagnose(_snapshot(training={"hoursUntilTrainingReady": 12.0, "trainingReadyHours": 24}), now=NOW)
    waiting = next(item for item in items if item["code"] == "waiting_training_ready")
    assert waiting["severity"] == "watch"
    assert "12h" in waiting["detail"]


def test_ready_to_train_when_labels_and_event_threshold_met() -> None:
    items = diagnose(
        _snapshot(
            behavior={
                "events": 600,
                "requests": 20,
                "impressions": 100,
                "outcomes": {"OBSERVING": 0, "MATURE": 0, "TRAINING_READY": 40},
                "mobileEvents": 600,
                "skips": 10,
                "completes": 10,
            },
            training={"newEvents": 600, "minimumNewEvents": 500, "hoursUntilTrainingReady": None},
        ),
        now=NOW,
    )
    ready = next(item for item in items if item["code"] == "ready_to_train")
    assert ready["action"] == "train"
    assert ready["severity"] == "action"


def test_test_server_pollution_and_reading_include_counts() -> None:
    snap = _snapshot(
        library={"tracks": 40, "tracksWithPath": 8, "testServers": 5, "servers": 6},
        embeddings={"audio": 0, "metadata": 40, "collaborative": 10, "userTaste": 1},
    )
    assert "test_server_pollution" in _codes(snap)
    text = reading(snap, now=NOW)
    assert "5 of 6 server rows look like test leftovers" in text
    assert "8/40" in text


def test_no_mobile_events_and_no_skip_are_distinct() -> None:
    assert "no_mobile_events" in _codes(
        _snapshot(behavior={"events": 10, "requests": 1, "impressions": 1, "mobileEvents": 0, "skips": 0, "completes": 0,
                            "outcomes": {"OBSERVING": 1, "MATURE": 0, "TRAINING_READY": 0}})
    )
    assert "no_skip_or_complete" in _codes(
        _snapshot(behavior={"events": 10, "requests": 1, "impressions": 1, "mobileEvents": 10, "skips": 0, "completes": 0,
                            "outcomes": {"OBSERVING": 1, "MATURE": 0, "TRAINING_READY": 0}})
    )


def test_healthy_when_trained_model_and_no_gaps() -> None:
    items = diagnose(
        _snapshot(
            health={"modelVersion": "2026-01-01-001", "jellyfinConfigured": True},
            behavior={
                "events": 80,
                "requests": 20,
                "impressions": 80,
                "outcomes": {"OBSERVING": 2, "MATURE": 0, "TRAINING_READY": 40},
                "mobileEvents": 80,
                "skips": 4,
                "completes": 8,
            },
            models=[{"version": "2026-01-01-001", "status": "ACTIVE", "ndcg": 0.4}],
            training={"newEvents": 10, "minimumNewEvents": 500, "hoursUntilTrainingReady": None},
        ),
        now=NOW,
    )
    assert [item["code"] for item in items] == ["healthy"]


def test_primary_action_follows_pipeline_order() -> None:
    items = diagnose(
        _snapshot(
            library={"tracks": 100, "tracksWithPath": 20, "testServers": 0, "servers": 1},
            embeddings={"audio": 0, "metadata": 0, "collaborative": 0, "userTaste": 0},
            behavior={
                "events": 10,
                "requests": 2,
                "impressions": 8,
                "outcomes": {"OBSERVING": 2, "MATURE": 0, "TRAINING_READY": 0},
                "mobileEvents": 10,
                "skips": 1,
                "completes": 1,
            },
        ),
        now=NOW,
    )
    actions = [item["code"] for item in items if item["severity"] == "action"]
    assert actions[0] == "no_metadata_embeddings"


def test_empty_mount_is_not_a_running_scan() -> None:
    items = diagnose(
        _snapshot(
            library={"tracks": 40, "tracksWithPath": 0, "tracksWithRecordedPath": 4, "testServers": 0, "servers": 1},
            embeddings={"audio": 0, "metadata": 40, "collaborative": 10, "userTaste": 1},
            media={
                "filesVisible": 0,
                "empty": True,
                "roots": [{"root": "/media/music", "exists": True, "isDir": True, "files": 0, "topLevel": []}],
                "sourcePrefixes": {"/Media/Music": 4},
            },
        ),
        now=NOW,
    )
    empty = next(item for item in items if item["code"] == "empty_mount")
    assert empty["severity"] == "action"
    assert empty.get("action") in {None, ""}
    assert "not waiting on a scan" in empty["next"].lower() or "not waiting on a scan" in empty["detail"].lower()
    assert "audio_pending" not in [item["code"] for item in items]


def test_is_test_server_heuristics() -> None:
    assert _is_test_server("srv-abc", "Home") is True
    assert _is_test_server("rec-1", "x") is True
    assert _is_test_server("HomeShort", "Home") is True
    assert _is_test_server("a" * 32, "Home") is False
    assert _is_test_server("a" * 32, "Living room") is False
