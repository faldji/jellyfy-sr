"""Build metadata, audio, and taste embeddings; only stale or missing rows are recomputed."""

from __future__ import annotations

import logging
import uuid
from collections import defaultdict
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from sqlalchemy import select
from sqlalchemy.orm import Session

from jellyfy_sr.config import Settings
from jellyfy_sr.db.models import Album, Artist, Track, User, UserTrackState
from jellyfy_sr.db.repositories import utcnow
from jellyfy_sr.embeddings.audio import CLAP_DIMS, embed_file, preflight_clap
from jellyfy_sr.embeddings.metadata import (
    METADATA_DIMS,
    METADATA_MODEL,
    METADATA_VERSION,
    embed_track,
    metadata_source_hashes,
)
from jellyfy_sr.embeddings.store import (
    AUDIO,
    LONG_TERM_TASTE,
    METADATA,
    RECENT_TASTE,
    track_embeddings,
    upsert_track_embedding,
    upsert_user_embedding,
)
from jellyfy_sr.embeddings.taste import state_weight, taste_vector
from jellyfy_sr.embeddings.vector import to_tuple
from jellyfy_sr.jellyfin.media import hash_file_timed, inspect_media_roots, resolve_media_path_timed

log = logging.getLogger(__name__)


class JobCancelled(RuntimeError):
    """Raised when an admin job is stopped from /admin."""


@dataclass
class EmbeddingReport:
    metadata_upserted: int = 0
    metadata_skipped: int = 0
    audio_upserted: int = 0
    audio_skipped: int = 0
    audio_deliberately_skipped: int = 0
    audio_unavailable: int = 0
    audio_failed: int = 0
    users_taste: int = 0
    errors: list[str] = field(default_factory=list)


ProgressFn = Callable[[dict[str, Any]], None]
StopFn = Callable[[], bool]


def _tick(on_progress: ProgressFn | None, should_stop: StopFn | None, **payload: Any) -> None:
    if should_stop and should_stop():
        raise JobCancelled("cancelled")
    if on_progress:
        on_progress(payload)


def build_embeddings(
    session: Session,
    settings: Settings,
    *,
    full: bool = False,
    audio: bool = True,
    audio_limit: int | None = None,
    on_progress: ProgressFn | None = None,
    should_stop: StopFn | None = None,
) -> EmbeddingReport:
    """Commits as it goes, so an interrupted build resumes where it stopped."""
    report = EmbeddingReport()
    tracks = list(session.scalars(select(Track).where(Track.available.is_(True)).order_by(Track.id)))
    if not tracks:
        return report
    metadata = _build_metadata(session, tracks, report, full=full, on_progress=on_progress, should_stop=should_stop)
    session.commit()
    if audio:
        preflight_clap(settings.embeddings.audio_model, settings.embeddings.audio_revision)
        _build_audio(
            session,
            settings,
            tracks,
            report,
            full=full,
            limit=audio_limit,
            on_progress=on_progress,
            should_stop=should_stop,
        )
    else:
        report.audio_deliberately_skipped = len(tracks)
    _tick(on_progress, should_stop, phase="taste", message="user taste")
    _build_taste(session, settings, metadata, report)
    session.commit()
    return report


def _build_metadata(
    session: Session,
    tracks: list[Track],
    report: EmbeddingReport,
    *,
    full: bool,
    on_progress: ProgressFn | None,
    should_stop: StopFn | None,
) -> dict[uuid.UUID, tuple[float, ...]]:
    artists = {row.id: row for row in session.scalars(select(Artist).where(Artist.available.is_(True)))}
    albums = {row.id: row for row in session.scalars(select(Album).where(Album.available.is_(True)))}
    hashes = metadata_source_hashes(tracks, artists, albums)
    vectors = (
        {}
        if full
        else track_embeddings(
            session,
            kind=METADATA,
            model_name=METADATA_MODEL,
            model_version=METADATA_VERSION,
            source_hashes=hashes,
            dimensions=METADATA_DIMS,
        )
    )
    report.metadata_skipped = len(vectors)
    for index, track in enumerate(tracks, start=1):
        if index % 50 == 0 or should_stop:
            _tick(
                on_progress,
                should_stop,
                phase="metadata",
                done=index,
                total=len(tracks),
                message=f"metadata {index}/{len(tracks)}",
            )
        if track.id in vectors:
            continue
        artist = artists.get(track.artist_id) if track.artist_id else None
        album = albums.get(track.album_id) if track.album_id else None
        vector = embed_track(
            title=track.title,
            genres=track.genres or (),
            tags=track.tags or (),
            year=track.year,
            artist_name=artist.name if artist else None,
            artist_genres=artist.genres if artist else (),
            album_name=album.name if album else None,
        )
        upsert_track_embedding(
            session,
            track_id=track.id,
            kind=METADATA,
            model_name=METADATA_MODEL,
            model_version=METADATA_VERSION,
            vector=vector,
            source_hash=hashes[track.id],
        )
        vectors[track.id] = to_tuple(vector)
        report.metadata_upserted += 1
    return vectors


def _build_audio(
    session: Session,
    settings: Settings,
    tracks: list[Track],
    report: EmbeddingReport,
    *,
    full: bool,
    limit: int | None,
    on_progress: ProgressFn | None,
    should_stop: StopFn | None,
) -> None:
    config = settings.embeddings
    existing = (
        set()
        if full
        else set(
            track_embeddings(
                session,
                kind=AUDIO,
                model_name=config.audio_model,
                model_version=config.audio_revision,
                source_hashes={track.id: track.media_hash for track in tracks},
                dimensions=CLAP_DIMS,
            )
        )
    )
    pending = [track for track in tracks if track.id not in existing]
    report.audio_skipped = len(existing)
    peek = inspect_media_roots(settings.media.paths)
    if peek.get("empty") or peek.get("hung"):
        report.audio_unavailable = len(pending)
        report.errors.append("media mount empty or not responding; skipped audio")
        _tick(on_progress, should_stop, phase="audio", done=0, total=0, message=report.errors[-1])
        return

    target = len(pending) if limit is None else min(limit, len(pending))
    processed = 0
    resolve_failures = 0

    def audio_tick(message: str) -> None:
        _tick(
            on_progress,
            should_stop,
            phase="audio",
            done=processed,
            total=target,
            skipped=report.audio_skipped,
            upserted=report.audio_upserted,
            failed=report.audio_failed,
            unavailable=report.audio_unavailable,
            message=message,
        )

    audio_tick("starting audio")
    for index, track in enumerate(pending):
        if processed >= target:
            report.audio_deliberately_skipped = len(pending) - index
            break
        if resolve_failures >= 8:
            leftover = len(pending) - index
            report.audio_unavailable += leftover
            report.errors.append(f"gave up resolving media paths after 8 failures; skipped {leftover} remaining")
            break
        audio_tick(f"resolving {track.title or track.jellyfin_id}")
        extra = track.extra_metadata or {}
        source = extra.get("sourcePath") if isinstance(extra, dict) else None
        path = resolve_media_path_timed(track.media_path, settings.media.paths)
        if path is None:
            path = resolve_media_path_timed(str(source) if source else None, settings.media.paths)
        if path is None:
            report.audio_unavailable += 1
            resolve_failures += 1
            continue
        resolve_failures = 0
        track.media_path = str(path)
        if not track.media_hash:
            try:
                track.media_hash = hash_file_timed(path)
            except (OSError, TimeoutError) as exc:
                report.audio_failed += 1
                report.errors.append(f"{track.jellyfin_id}: hash failed: {exc}")
                continue
        processed += 1
        audio_tick(f"audio {processed}/{target}: {track.title}")
        try:
            vector = embed_file(
                Path(path),
                model_name=config.audio_model,
                revision=config.audio_revision,
                seconds=config.audio_seconds,
                windows=config.audio_windows,
            )
        except Exception as exc:
            report.audio_failed += 1
            report.errors.append(f"{track.jellyfin_id}: {exc}")
            log.exception("Audio embedding failed for %s", track.jellyfin_id)
            continue
        if vector is None:
            report.audio_failed += 1
            report.errors.append(f"{track.jellyfin_id}: could not decode audio")
            continue
        upsert_track_embedding(
            session,
            track_id=track.id,
            kind=AUDIO,
            model_name=config.audio_model,
            model_version=config.audio_revision,
            vector=vector,
            source_hash=track.media_hash,
        )
        session.commit()
        report.audio_upserted += 1
    session.commit()


def _build_taste(
    session: Session,
    settings: Settings,
    vectors: dict[uuid.UUID, tuple[float, ...]],
    report: EmbeddingReport,
) -> None:
    by_user: dict[uuid.UUID, list[tuple[uuid.UUID, float, object]]] = defaultdict(list)
    for state in session.scalars(select(UserTrackState)):
        weight = state_weight(
            is_favorite=state.is_favorite, play_count=state.play_count, total_play_ms=state.total_play_ms
        )
        if weight > 0:
            by_user[state.user_id].append((state.track_id, weight, state.last_played_at))

    config = settings.embeddings
    as_of = utcnow()
    for user in session.scalars(select(User).where(User.available.is_(True))):
        states = by_user.get(user.id, [])
        long_vec = taste_vector(states, vectors, as_of=as_of, half_life_days=config.long_taste_half_life_days)
        if long_vec is None:
            continue
        recent_vec = taste_vector(
            states,
            vectors,
            recent_n=config.recent_window,
            as_of=as_of,
            half_life_days=config.recent_taste_half_life_days,
        )
        for kind, vector in ((LONG_TERM_TASTE, long_vec), (RECENT_TASTE, recent_vec)):
            if vector is not None:
                upsert_user_embedding(
                    session,
                    user_id=user.id,
                    kind=kind,
                    model_name=METADATA_MODEL,
                    model_version=METADATA_VERSION,
                    vector=vector,
                )
        report.users_taste += 1
