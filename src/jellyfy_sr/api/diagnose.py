"""Deterministic operator attention from a status snapshot."""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any

_JOB_ACTION = {
    "sync": "sync",
    "outcomes": "outcomes",
    "embeddings": "embed",
    "train": "train",
}

# A running job blocks every button that would start the same worker.
_RUNNING_ACTIONS = {
    "sync": frozenset({"sync", "sync-full"}),
    "outcomes": frozenset({"outcomes"}),
    "embeddings": frozenset({"embed", "embed-meta"}),
    "train": frozenset({"train", "train-dry", "train-promote"}),
}

# Pipeline order. Severity sort is stable, so this is the operator sequence.
_CODES = (
    "job_running",
    "last_job_failed",
    "last_job_cancelled",
    "no_jellyfin_token",
    "empty_library",
    "never_synced",
    "stale_sync",
    "no_metadata_embeddings",
    "incomplete_metadata",
    "empty_mount",
    "no_audio_files",
    "audio_pending",
    "no_collaborative",
    "no_taste",
    "test_server_pollution",
    "no_requests",
    "no_impressions",
    "no_mobile_events",
    "no_skip_or_complete",
    "stale_events",
    "outcomes_overdue",
    "waiting_training_ready",
    "ready_to_train",
    "few_new_events",
    "baseline_serving",
    "healthy",
)
_CODE_ORDER = {code: index for index, code in enumerate(_CODES)}


def _parse(ts: str | None) -> datetime | None:
    if not ts:
        return None
    try:
        return datetime.strptime(ts, "%Y-%m-%dT%H:%M:%SZ").replace(tzinfo=timezone.utc)
    except ValueError:
        return None


def _hours_ago(ts: str | None, now: datetime) -> float | None:
    parsed = _parse(ts)
    if parsed is None:
        return None
    return max(0.0, (now - parsed).total_seconds() / 3600.0)


def _pct(part: int, whole: int) -> float | None:
    if whole <= 0:
        return None
    return round(100.0 * part / whole, 1)


def _media_root_names(media: dict[str, Any]) -> str:
    names: list[str] = []
    for item in media.get("roots") or []:
        if isinstance(item, dict):
            name = str(item.get("root") or "")
        else:
            name = str(item)
        if name:
            names.append(name)
    return ", ".join(names)


def _fmt_pct(part: int, whole: int) -> str:
    pct = _pct(part, whole)
    if pct is None:
        return f"{part}/{whole}"
    return f"{part}/{whole} ({pct:g}%)"


def _item(
    severity: str,
    code: str,
    title: str,
    detail: str,
    *,
    next_step: str,
    action: str | None = None,
) -> dict[str, Any]:
    return {
        "severity": severity,
        "code": code,
        "title": title,
        "detail": detail,
        "next": next_step,
        "action": action,
    }


def reading(snapshot: dict[str, Any], *, now: datetime | None = None) -> str:
    """One deterministic sentence built only from snapshot counts."""
    now = now or datetime.now(timezone.utc)
    if now.tzinfo is None:
        now = now.replace(tzinfo=timezone.utc)
    health = snapshot.get("health") or {}
    library = snapshot.get("library") or {}
    behavior = snapshot.get("behavior") or {}
    embeddings = snapshot.get("embeddings") or {}
    training = snapshot.get("training") or {}
    outcomes = behavior.get("outcomes") or {}
    tracks = int(library.get("tracks") or 0)
    with_path = int(library.get("tracksWithPath") or 0)
    test_servers = int(library.get("testServers") or 0)
    servers = int(library.get("servers") or 0)
    events = int(behavior.get("events") or 0)
    requests = int(behavior.get("requests") or 0)
    mobile = int(behavior.get("mobileEvents") or 0)
    skips = int(behavior.get("skips") or 0)
    completes = int(behavior.get("completes") or 0)
    ready = int(outcomes.get("TRAINING_READY") or 0)
    mature = int(outcomes.get("MATURE") or 0)
    observing = int(outcomes.get("OBSERVING") or 0)
    hours_until = _hours_until_ready(training, now)
    media = snapshot.get("media")
    if media is None:
        mount_line = None
    elif media.get("hung"):
        mount_line = "media mount timed out (not walked)"
    elif media.get("empty"):
        mount_line = "0 files visible under the media mount"
    else:
        mount_line = "media mount has top-level folders (file count skipped)"
    parts = [
        f"serving {health.get('modelVersion') or 'baseline-v0.1'}",
        f"{tracks} tracks, {_fmt_pct(with_path, tracks)} with a recorded path",
        mount_line,
        (
            f"{int(embeddings.get('audio') or 0)} audio / "
            f"{int(embeddings.get('metadata') or 0)} metadata / "
            f"{int(embeddings.get('collaborative') or 0)} CF / "
            f"{int(embeddings.get('userTaste') or 0)} taste"
        ),
        f"{events} events ({skips} SKIP, {completes} PLAY_COMPLETE, {mobile} from the player)",
        f"{requests} recommendation requests",
        f"{observing} observing / {mature} mature / {ready} training-ready",
    ]
    if test_servers:
        parts.append(f"{test_servers} of {servers} server rows look like test leftovers")
    if hours_until is not None and ready == 0 and mature > 0:
        if hours_until <= 0:
            parts.append("oldest mature row is past the training-ready window")
        else:
            parts.append(f"{hours_until:g}h until the oldest mature row can become TRAINING_READY")
    return " · ".join(part for part in parts if part)


def job_progress_text(latest_job: dict[str, Any] | None) -> str:
    """One line from ManualJob.progress for the banner and attention detail."""
    if not latest_job:
        return ""
    progress = latest_job.get("progress")
    if not isinstance(progress, dict) or not progress:
        return ""
    message = str(progress.get("message") or "").strip()
    phase = str(progress.get("phase") or "").strip()
    parts: list[str] = []
    if message:
        parts.append(message)
    elif phase:
        parts.append(phase)
    done, total = progress.get("done"), progress.get("total")
    if done is not None and total is not None:
        counts = f"{done}/{total}"
        if counts not in (message or ""):
            parts.append(counts)
    if progress.get("scanned") is not None:
        parts.append(f"looked at {progress['scanned']}")
    if progress.get("skipped"):
        parts.append(f"{progress['skipped']} already embedded")
    if progress.get("upserted"):
        parts.append(f"{progress['upserted']} written")
    if progress.get("unavailable"):
        parts.append(f"{progress['unavailable']} missing files")
    if progress.get("failed"):
        parts.append(f"{progress['failed']} failed")
    return " · ".join(parts)


def _running_actions(latest_job: dict[str, Any] | None) -> frozenset[str]:
    if not latest_job or latest_job.get("status") != "running":
        return frozenset()
    name = str(latest_job.get("name") or "")
    return _RUNNING_ACTIONS.get(name, frozenset({name}) if name else frozenset())


def _hours_until_ready(training: dict[str, Any], now: datetime) -> float | None:
    raw = training.get("hoursUntilTrainingReady")
    if raw is not None:
        return max(0.0, float(raw))
    ready_hours = int(training.get("trainingReadyHours") or 24)
    age = _hours_ago(training.get("oldestMatureShownAt"), now)
    if age is None:
        return None
    return round(max(0.0, ready_hours - age), 1)


def diagnose(snapshot: dict[str, Any], *, now: datetime | None = None) -> list[dict[str, Any]]:
    """Same numbers always produce the same ordered attention list."""
    now = now or datetime.now(timezone.utc)
    if now.tzinfo is None:
        now = now.replace(tzinfo=timezone.utc)
    health = snapshot.get("health") or {}
    library = snapshot.get("library") or {}
    behavior = snapshot.get("behavior") or {}
    embeddings = snapshot.get("embeddings") or {}
    training = snapshot.get("training") or {}
    models = snapshot.get("models") or []
    sync_rows = snapshot.get("sync") or []
    latest_job = snapshot.get("latestJob")
    outcomes = behavior.get("outcomes") or {}

    tracks = int(library.get("tracks") or 0)
    with_path = int(library.get("tracksWithPath") or 0)
    servers = int(library.get("servers") or 0)
    test_servers = int(library.get("testServers") or 0)
    events = int(behavior.get("events") or 0)
    requests = int(behavior.get("requests") or 0)
    impressions = int(behavior.get("impressions") or 0)
    mobile = int(behavior.get("mobileEvents") or 0)
    skips = int(behavior.get("skips") or 0)
    completes = int(behavior.get("completes") or 0)
    ready = int(outcomes.get("TRAINING_READY") or 0)
    mature = int(outcomes.get("MATURE") or 0)
    observing = int(outcomes.get("OBSERVING") or 0)
    audio = int(embeddings.get("audio") or 0)
    metadata = int(embeddings.get("metadata") or 0)
    collaborative = int(embeddings.get("collaborative") or 0)
    taste = int(embeddings.get("userTaste") or 0)
    new_events = int(training.get("newEvents") or 0)
    minimum = int(training.get("minimumNewEvents") or 500)
    ready_hours = int(training.get("trainingReadyHours") or 24)
    hours_until = _hours_until_ready(training, now)
    jellyfin = bool(health.get("jellyfinConfigured"))
    model_version = str(health.get("modelVersion") or "baseline-v0.1")

    items: list[dict[str, Any]] = []
    running = _running_actions(latest_job if isinstance(latest_job, dict) else None)

    if latest_job and latest_job.get("status") == "running":
        job_name = str(latest_job.get("name") or "job")
        started = latest_job.get("started_at") or "just now"
        progress_text = job_progress_text(latest_job if isinstance(latest_job, dict) else None)
        detail = (
            f"{progress_text}. Started {started}. Other admin jobs are blocked until it finishes or you stop it."
            if progress_text
            else f"Started {started}. Other admin jobs are blocked until it finishes or you stop it. "
            "The Audio embeds card only changes after a vector is written."
        )
        items.append(
            _item(
                "running",
                "job_running",
                f"{job_name} is running",
                detail,
                next_step="Use Stop if this hangs. The banner shows live phase and counts.",
            )
        )

    if latest_job and latest_job.get("status") == "error":
        job_name = str(latest_job.get("name") or "")
        items.append(
            _item(
                "action",
                "last_job_failed",
                "Last admin job failed",
                f"{job_name}: {latest_job.get('error') or 'error'}",
                next_step="Read the error, fix the cause, then retry that job.",
                action=_JOB_ACTION.get(job_name, job_name or None),
            )
        )

    if latest_job and latest_job.get("status") == "cancelled":
        job_name = str(latest_job.get("name") or "job")
        items.append(
            _item(
                "watch",
                "last_job_cancelled",
                "Last admin job was stopped",
                f"{job_name} was stopped from admin.",
                next_step="Start it again if you still need the work.",
                action=_JOB_ACTION.get(job_name, job_name or None),
            )
        )

    if not jellyfin:
        items.append(
            _item(
                "action",
                "no_jellyfin_token",
                "Jellyfin API token is not set",
                "Scheduled sync is off. The local projection will not update from Jellyfin.",
                next_step="Set JELLYFY_JELLYFIN__API_TOKEN and run Sync.",
                action="sync",
            )
        )
    elif tracks == 0:
        items.append(
            _item(
                "action",
                "empty_library",
                "No tracks in the local projection",
                "Generators have nothing to recommend.",
                next_step="Run Sync (full if this is the first time).",
                action="sync",
            )
        )
    else:
        latest_sync = None
        for row in sync_rows:
            age = _hours_ago(row.get("libraryAt") or row.get("playbackAt"), now)
            if age is None:
                continue
            if latest_sync is None or age < latest_sync:
                latest_sync = age
        if latest_sync is None:
            items.append(
                _item(
                    "action",
                    "never_synced",
                    "No successful sync timestamp",
                    f"{tracks} tracks exist but sync_state has no usable time.",
                    next_step="Run Sync and confirm a recent timestamp appears.",
                    action="sync",
                )
            )
        elif latest_sync > 1.0:
            items.append(
                _item(
                    "watch" if latest_sync < 6 else "action",
                    "stale_sync",
                    "Sync is stale",
                    f"Newest library sync is {latest_sync:.1f} hours old.",
                    next_step="Run Sync. If it fails, check Jellyfin URL and token.",
                    action="sync",
                )
            )

    if tracks > 0 and metadata == 0:
        items.append(
            _item(
                "action",
                "no_metadata_embeddings",
                "Metadata embeddings are missing",
                f"0 of {tracks} tracks have metadata vectors. Taste and content neighbors are weak.",
                next_step="Run Embeddings (no audio) first.",
                action="embed-meta",
            )
        )
    elif tracks > 0 and metadata < tracks:
        items.append(
            _item(
                "watch",
                "incomplete_metadata",
                "Metadata embeddings are incomplete",
                f"{_fmt_pct(metadata, tracks)} tracks have metadata vectors.",
                next_step="Run Embeddings (no audio) to fill the rest.",
                action="embed-meta",
            )
        )

    media = snapshot.get("media")
    files_visible = (media or {}).get("filesVisible")
    prefixes = (media or {}).get("sourcePrefixes") or {}
    prefix_hint = ", ".join(f"{name} ×{count}" for name, count in list(prefixes.items())[:3])
    if tracks > 0 and media is not None and media.get("hung"):
        items.append(
            _item(
                "watch",
                "empty_mount",
                "Media mount is not responding",
                f"{_media_root_names(media) or 'the configured roots'} timed out. "
                "A full file walk is no longer used; the share is likely a hanging SMB/9p bind.",
                next_step="Do not wait on Sync. Mount the library so Docker can list /media/music, then Embeddings.",
            )
        )
    elif tracks > 0 and media is not None and (media.get("empty") or files_visible == 0):
        items.append(
            _item(
                "action",
                "empty_mount",
                "The media mount is empty — no scan is running",
                f"0 files are visible under {_media_root_names(media) or 'the configured roots'}. "
                f"{int(library.get('tracksWithRecordedPath') or 0)} DB paths are recorded"
                + (f"; Jellyfin paths look like {prefix_hint}" if prefix_hint else "")
                + ". Docker Desktop does not see a WSL/SMB share such as a Freebox mount at /mnt/music. "
                "Incremental sync will not fill audio until the container can list those files.",
                next_step="Mount the music share so files appear at /media/music inside the API container "
                "(CIFS/SMB volume, or a local disk Docker can bind), then Sync and Embeddings. "
                "This is not waiting on a scan.",
            )
        )
    elif tracks > 0 and with_path == 0 and audio == 0:
        items.append(
            _item(
                "watch",
                "no_audio_files",
                "Audio embeddings cannot run",
                f"0 of {tracks} tracks have a resolvable media_path inside the API container. "
                "The audio generator will stay empty.",
                next_step="Point JELLYFY_MEDIA_PATH at the same files Jellyfin uses, then Sync and Embeddings.",
                action="sync",
            )
        )
    elif tracks > 0 and with_path > 0 and audio < with_path:
        items.append(
            _item(
                "action",
                "audio_pending",
                "Audio files are visible but not fully embedded",
                f"{_fmt_pct(audio, with_path)} path-backed tracks have audio vectors.",
                next_step="Run Embeddings (includes audio). It processes a batch per click.",
                action="embed",
            )
        )

    if events > 0 and collaborative == 0:
        items.append(
            _item(
                "watch",
                "no_collaborative",
                "Collaborative embeddings are missing",
                f"{events} events exist but 0 CF track vectors. Similar-listener neighbors will be empty.",
                next_step="Run Embeddings (no audio). CF is computed from the event matrix.",
                action="embed-meta",
            )
        )

    if events > 0 and taste == 0:
        items.append(
            _item(
                "watch",
                "no_taste",
                "No user taste vectors",
                f"{events} events exist but 0 long-term taste embeddings.",
                next_step="Run Embeddings after metadata vectors exist.",
                action="embed-meta",
            )
        )

    if test_servers >= 5:
        items.append(
            _item(
                "watch",
                "test_server_pollution",
                "Test servers are mixed into this database",
                f"{test_servers} of {servers} server rows look like pytest leftovers (name Home / srv-* ids).",
                next_step="Use a dedicated database for play, or delete leftover library.servers from tests.",
            )
        )

    if tracks > 0 and requests == 0:
        items.append(
            _item(
                "watch",
                "no_requests",
                "No recommendation requests yet",
                "The player plugin is off, pointed at the wrong SR URL, or unused.",
                next_step="Enable Smart Recommendations in the player and open Home or Radio.",
            )
        )
    elif requests > 0 and impressions == 0:
        items.append(
            _item(
                "watch",
                "no_impressions",
                "Requests exist but no impressions were stored",
                f"{requests} recommendation requests, 0 impressions. Ranking ran but nothing was recorded for outcomes.",
                next_step="Open Home or Radio again and confirm the player is calling SR, then Recompute outcomes.",
                action="outcomes",
            )
        )

    if events > 0 and mobile == 0:
        items.append(
            _item(
                "watch",
                "no_mobile_events",
                "No jellyfy-mobile events",
                f"All {events} events are from other sources. Skip vs complete will not be explicit.",
                next_step="Turn the player plugin on so play/skip/favorite POST to /api/v1/events.",
            )
        )
    elif mobile > 0 and skips == 0 and completes == 0:
        items.append(
            _item(
                "watch",
                "no_skip_or_complete",
                "Mobile events lack SKIP and PLAY_COMPLETE",
                f"{mobile} mobile events recorded, but 0 skips and 0 completes.",
                next_step="Play through and skip tracks in the player with the plugin on.",
            )
        )

    event_age = _hours_ago(behavior.get("lastEventAt"), now)
    if events > 0 and event_age is not None and event_age > 24:
        items.append(
            _item(
                "watch",
                "stale_events",
                "No recent listening events",
                f"Newest event is {event_age:.1f} hours old.",
                next_step="Play something with the plugin on, then Refresh.",
            )
        )

    if ready == 0 and (mature > 0 or observing > 0 or requests > 0):
        if mature > 0 and hours_until is not None and hours_until <= 0:
            items.append(
                _item(
                    "action",
                    "outcomes_overdue",
                    "Mature rows should already be TRAINING_READY",
                    f"{mature} mature, {ready} training-ready. The oldest mature impression is past the "
                    f"{ready_hours}h window.",
                    next_step="Click Recompute outcomes. Train stays skipped until TRAINING_READY > 0.",
                    action="outcomes",
                )
            )
        else:
            wait = f"{hours_until:g}h" if hours_until is not None else f"~{ready_hours}h"
            items.append(
                _item(
                    "watch",
                    "waiting_training_ready",
                    "Nothing is TRAINING_READY yet",
                    f"{observing} observing, {mature} mature, {ready} training-ready. "
                    f"A row becomes TRAINING_READY {ready_hours}h after it was shown"
                    + (f"; oldest mature row has {wait} left." if mature > 0 else "."),
                    next_step=f"Wait {wait}, then click Recompute outcomes. Train will skip until then.",
                )
            )
    elif ready > 0 and not models and new_events >= minimum:
        items.append(
            _item(
                "action",
                "ready_to_train",
                "Enough data to train a first model",
                f"{ready} TRAINING_READY rows and {new_events} new events (minimum {minimum}). Still serving {model_version}.",
                next_step="Run Train, inspect NDCG@10, then promote only if it beats the active model.",
                action="train",
            )
        )
    elif ready > 0 and not models:
        items.append(
            _item(
                "watch",
                "few_new_events",
                "Labels exist but the daily train threshold is not met",
                f"{ready} TRAINING_READY rows; {new_events} new events < {minimum}.",
                next_step="Keep listening, or run Train dry-run to see the split without writing a bundle.",
                action="train-dry",
            )
        )

    if model_version == "baseline-v0.1" and not models and ready == 0:
        items.append(
            _item(
                "ok",
                "baseline_serving",
                "Serving the deterministic baseline",
                "No trained bundle is active. Home/radio can still work from metadata, CF, and taste.",
                next_step="Keep the plugin on. Train only after TRAINING_READY > 0.",
            )
        )

    if not items:
        items.append(
            _item(
                "ok",
                "healthy",
                "No blocking gaps",
                f"Serving {model_version}. Library {tracks} tracks, {requests} requests, {ready} training-ready.",
                next_step="Use Refresh after you listen or after a job finishes.",
            )
        )

    if running:
        muted: list[dict[str, Any]] = []
        for item in items:
            if item.get("action") in running:
                muted.append(
                    {
                        **item,
                        "severity": "running",
                        "action": None,
                        "title": f"{item['title']} — already running",
                        "next": "This job is already running. Wait for it to finish.",
                    }
                )
            else:
                muted.append(item)
        items = muted

    severity_order = {"running": 0, "action": 1, "watch": 2, "ok": 3}
    items.sort(key=lambda row: (severity_order.get(row["severity"], 9), _CODE_ORDER.get(row["code"], 99)))
    return items
