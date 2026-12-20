"""Build metadata, audio, collaborative, and taste embeddings asynchronously."""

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
from jellyfy_sr.embeddings.audio import audio_model_id, embed_file, mark_audio_computed, needs_audio_recompute
from jellyfy_sr.embeddings.collaborative import factorize, interaction_weight
from jellyfy_sr.embeddings.metadata import embed_track
from jellyfy_sr.embeddings.store import (
    existing_track_embeddings,
    upsert_artist_embedding,
    upsert_track_embedding,
    upsert_user_embedding,
)
from jellyfy_sr.embeddings.taste import state_weight, taste_vector
from jellyfy_sr.embeddings.vector import to_tuple, weighted_mean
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
    audio_unavailable: int = 0
    audio_failed: int = 0
    collaborative_tracks: int = 0
    collaborative_users: int = 0
    artist_embeddings: int = 0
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
    report = EmbeddingReport()
    tracks = list(session.scalars(select(Track).where(Track.available.is_(True))))
    artists = {row.id: row for row in session.scalars(select(Artist).where(Artist.available.is_(True)))}
    albums = {row.id: row for row in session.scalars(select(Album).where(Album.available.is_(True)))}
    if not tracks:
        return report

    _tick(on_progress, should_stop, phase="metadata", done=0, total=len(tracks), message=f"metadata 0/{len(tracks)}")
    meta_name = settings.embeddings.metadata_model
    meta_version = settings.embeddings.metadata_version
    existing_meta = existing_track_embeddings(
        session, embedding_type="metadata", model_name=meta_name, model_version=meta_version
    )
    metadata_vectors: dict[uuid.UUID, tuple[float, ...]] = {}
    for track in tracks:
        current = existing_meta.get(track.id)
        stale = current is None or track.updated_at > current.created_at
        if current is not None and current.embedding is not None and not full and not stale:
            metadata_vectors[track.id] = tuple(float(value) for value in current.embedding)
            report.metadata_skipped += 1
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
            dims=settings.embeddings.metadata_dims,
        )
        upsert_track_embedding(
            session,
            track_id=track.id,
            embedding_type="metadata",
            model_name=meta_name,
            model_version=meta_version,
            vector=vector,
        )
        metadata_vectors[track.id] = to_tuple(vector)
        report.metadata_upserted += 1
        done = report.metadata_upserted + report.metadata_skipped
        if done % 50 == 0 or should_stop:
            _tick(
                on_progress,
                should_stop,
                phase="metadata",
                done=done,
                total=len(tracks),
                message=f"metadata {done}/{len(tracks)}",
            )

    report.artist_embeddings = _store_artist_means(
        session,
        tracks,
        metadata_vectors,
        embedding_type="metadata",
        model_name=meta_name,
        model_version=meta_version,
    )

    if audio:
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

    _tick(on_progress, should_stop, phase="collaborative", message="collaborative + taste")
    states = list(session.scalars(select(UserTrackState)))
    weights: dict[uuid.UUID, dict[uuid.UUID, float]] = defaultdict(dict)
    by_user: dict[uuid.UUID, list[tuple[uuid.UUID, float, object]]] = defaultdict(list)
    for state in states:
        weight = interaction_weight(
            is_favorite=state.is_favorite, play_count=state.play_count, total_play_ms=state.total_play_ms
        )
        taste_w = state_weight(
            is_favorite=state.is_favorite, play_count=state.play_count, total_play_ms=state.total_play_ms
        )
        if weight > 0:
            weights[state.user_id][state.track_id] = weight
        if taste_w > 0:
            by_user[state.user_id].append((state.track_id, taste_w, state.last_played_at))

    user_cf, track_cf = factorize(weights, dims=settings.embeddings.collaborative_dims)
    for track_id, vector in track_cf.items():
        upsert_track_embedding(
            session,
            track_id=track_id,
            embedding_type="collaborative",
            model_name=settings.embeddings.collaborative_model,
            model_version=settings.embeddings.collaborative_version,
            vector=vector,
        )
    for user_id, vector in user_cf.items():
        upsert_user_embedding(
            session,
            user_id=user_id,
            embedding_type="collaborative",
            model_name=settings.embeddings.collaborative_model,
            model_version=settings.embeddings.collaborative_version,
            vector=vector,
        )
    report.collaborative_tracks = len(track_cf)
    report.collaborative_users = len(user_cf)
    if track_cf:
        report.artist_embeddings += _store_artist_means(
            session,
            tracks,
            {track_id: to_tuple(vector) for track_id, vector in track_cf.items()},
            embedding_type="collaborative",
            model_name=settings.embeddings.collaborative_model,
            model_version=settings.embeddings.collaborative_version,
        )

    recent_n = settings.embeddings.recent_window
    for user in session.scalars(select(User).where(User.available.is_(True))):
        long_vec = taste_vector(by_user.get(user.id, []), metadata_vectors)
        recent_vec = taste_vector(by_user.get(user.id, []), metadata_vectors, recent_n=recent_n)
        if long_vec is None:
            continue
        upsert_user_embedding(
            session,
            user_id=user.id,
            embedding_type="long_term_taste",
            model_name=meta_name,
            model_version=meta_version,
            vector=long_vec,
        )
        if recent_vec is not None:
            upsert_user_embedding(
                session,
                user_id=user.id,
                embedding_type="recent_taste",
                model_name=meta_name,
                model_version=meta_version,
                vector=recent_vec,
            )
        report.users_taste += 1

    session.flush()
    return report


def _store_artist_means(
    session: Session,
    tracks: list[Track],
    vectors: dict[uuid.UUID, tuple[float, ...]],
    *,
    embedding_type: str,
    model_name: str,
    model_version: str,
) -> int:
    grouped: dict[uuid.UUID, list[tuple[float, ...]]] = defaultdict(list)
    for track in tracks:
        if track.artist_id and track.id in vectors:
            grouped[track.artist_id].append(vectors[track.id])
    count = 0
    for artist_id, items in grouped.items():
        mean = weighted_mean(items, [1.0] * len(items))
        if mean is None:
            continue
        upsert_artist_embedding(
            session,
            artist_id=artist_id,
            embedding_type=embedding_type,
            model_name=model_name,
            model_version=model_version,
            vector=mean,
        )
        count += 1
    return count


def _build_audio(
    session: Session,
    settings: Settings,
    tracks: list[Track],
    report: EmbeddingReport,
    *,
    full: bool,
    limit: int | None,
    on_progress: ProgressFn | None = None,
    should_stop: StopFn | None = None,
) -> None:
    model = settings.embeddings.audio_model
    version = settings.embeddings.audio_version
    model_id = audio_model_id(model, version)
    existing = existing_track_embeddings(session, embedding_type="audio", model_name=model, model_version=version)
    peek = inspect_media_roots(settings.media.paths)
    if peek.get("empty") or peek.get("hung"):
        report.audio_unavailable += sum(1 for track in tracks if track.id not in existing)
        report.errors.append("media mount empty or not responding; skipped audio")
        _tick(
            on_progress,
            should_stop,
            phase="audio",
            done=0,
            total=0,
            message="skipped audio: media mount empty or hung",
            upserted=0,
            unavailable=report.audio_unavailable,
        )
        return

    processed = 0
    resolve_failures = 0
    scanned = 0
    target = limit if limit is not None else len(tracks)

    def audio_tick(*, message: str, **extra: Any) -> None:
        _tick(
            on_progress,
            should_stop,
            phase="audio",
            done=processed,
            total=target,
            scanned=scanned,
            skipped=report.audio_skipped,
            upserted=report.audio_upserted,
            failed=report.audio_failed,
            unavailable=report.audio_unavailable,
            message=message,
            **extra,
        )

    audio_tick(message="starting audio")
    for index, track in enumerate(tracks):
        if should_stop and should_stop():
            raise JobCancelled("cancelled")
        if limit is not None and processed >= limit:
            break
        if (
            not full
            and track.id in existing
            and not needs_audio_recompute(track.extra_metadata or {}, track.media_hash, model_id=model_id)
        ):
            report.audio_skipped += 1
            if report.audio_skipped % 50 == 0:
                audio_tick(message=f"already embedded {report.audio_skipped}")
            continue
        if resolve_failures >= 8:
            leftover = 0
            for later in tracks[index:]:
                if (
                    not full
                    and later.id in existing
                    and not needs_audio_recompute(later.extra_metadata or {}, later.media_hash, model_id=model_id)
                ):
                    report.audio_skipped += 1
                    continue
                leftover += 1
            report.audio_unavailable += leftover
            report.errors.append(
                f"gave up resolving media paths after 8 failures; skipped {leftover} remaining"
            )
            audio_tick(message="gave up resolving media paths after 8 failures")
            break
        scanned += 1
        extra = track.extra_metadata or {}
        source = extra.get("sourcePath") if isinstance(extra, dict) else None
        audio_tick(message=f"resolving {track.title or track.jellyfin_id}")
        path = resolve_media_path_timed(track.media_path, settings.media.paths)
        if path is None:
            path = resolve_media_path_timed(str(source) if source else None, settings.media.paths)
        if path is None:
            report.audio_unavailable += 1
            resolve_failures += 1
            audio_tick(message=f"missing file ({resolve_failures} resolve failures)")
            continue
        resolve_failures = 0
        if track.media_path != str(path):
            track.media_path = str(path)
        media_hash = track.media_hash
        if not media_hash:
            try:
                media_hash = hash_file_timed(path)
                track.media_hash = media_hash
            except (OSError, TimeoutError) as exc:
                report.audio_failed += 1
                report.errors.append(f"{track.id}: hash failed: {exc}")
                continue
        if (
            not full
            and track.id in existing
            and not needs_audio_recompute(track.extra_metadata or {}, media_hash, model_id=model_id)
        ):
            report.audio_skipped += 1
            continue
        processed += 1
        audio_tick(message=f"audio {processed}/{target}: {track.title}")
        try:
            vector = embed_file(
                Path(path),
                sample_rate=settings.embeddings.sample_rate,
                seconds=settings.embeddings.audio_seconds,
                dims=settings.embeddings.audio_dims,
            )
        except Exception as exc:
            report.audio_failed += 1
            report.errors.append(f"{track.jellyfin_id}: {exc}")
            log.exception("Audio embedding failed for %s", track.jellyfin_id)
            continue
        if vector is None:
            report.audio_failed += 1
            continue
        upsert_track_embedding(
            session,
            track_id=track.id,
            embedding_type="audio",
            model_name=model,
            model_version=version,
            vector=vector,
        )
        track.extra_metadata = mark_audio_computed(track.extra_metadata or {}, media_hash, model_id=model_id)
        report.audio_upserted += 1
        session.commit()
        audio_tick(message=f"wrote {report.audio_upserted} audio vectors")

    if processed == 0 and report.audio_skipped and not report.errors:
        audio_tick(message=f"audio already present ({report.audio_skipped} skipped)")
