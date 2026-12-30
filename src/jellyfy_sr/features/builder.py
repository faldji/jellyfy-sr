"""FeatureBuilder: serving-time features, logged and reused by training."""

from __future__ import annotations

import math
from datetime import datetime, timedelta, timezone
from uuid import UUID

from jellyfy_sr.candidates.catalog import CatalogSnapshot, cosine, jaccard
from jellyfy_sr.candidates.metadata import (
    SIGNAL_FEATURES,
    metadata_query_signals,
)
from jellyfy_sr.db.models import ListeningEvent
from jellyfy_sr.domain.candidate import (
    ARTIST_SIMILARITY,
    AUDIO_SIMILARITY,
    EXPLORATION,
    METADATA,
    PERSONAL,
    SESSION,
    TASTE,
    Candidate,
    RecommendationContext,
)
from jellyfy_sr.domain.feedback import ListeningEventType
from jellyfy_sr.domain.recommendation import RecommendationType
from jellyfy_sr.features.vector import FeatureVector

_SURFACE_INDEX = {item: float(index) for index, item in enumerate(RecommendationType)}


def _aware(value: datetime) -> datetime:
    if value.tzinfo is None:
        return value.replace(tzinfo=timezone.utc)
    return value


class FeatureBuilder:
    def __init__(
        self,
        catalog: CatalogSnapshot,
        events: list[ListeningEvent] | None = None,
    ) -> None:
        self.catalog = catalog
        self.events = events or []
        # Candidate-independent work, shared by every build() of one request.
        self._events_at: dict[datetime, list[ListeningEvent]] = {}
        self._user_at: dict[datetime, list[tuple[str, float, bool]]] = {}
        self._taste_at: dict[tuple[datetime, bool], tuple[float, ...] | None] = {}
        self._artist_tracks: dict | None = None
        self._album_tracks: dict | None = None
        self._events_by_track: dict[datetime, dict[UUID, list[ListeningEvent]]] = {}
        self._plays: dict[tuple[datetime, str, UUID], int] = {}
        self._session_stats: dict[tuple[datetime, UUID, UUID], dict[str, float | bool]] = {}

    def _track_events(
        self, track_id, as_of: datetime, events: list[ListeningEvent]
    ) -> list[ListeningEvent]:
        index = self._events_by_track.get(as_of)
        if index is None:
            index = self._events_by_track[as_of] = {}
            for event in events:
                index.setdefault(event.track_id, []).append(event)
        return index.get(track_id, [])

    def _total_plays(self, kind: str, group_id, tracks: list, as_of: datetime) -> int:
        """Every listener's plays of an artist or album."""
        key = (as_of, kind, group_id)
        if key not in self._plays:
            self._plays[key] = sum(
                self._history(state, as_of)[0]
                for track in tracks
                for state in self._states_for_track(track.id).values()
            )
        return self._plays[key]

    def _tracks_for_artist(self, artist_id) -> list:
        if self._artist_tracks is None:
            self._artist_tracks = {}
            for track in self.catalog.tracks.values():
                self._artist_tracks.setdefault(track.artist_id, []).append(track)
        return self._artist_tracks.get(artist_id, [])

    def _tracks_for_album(self, album_id) -> list:
        if self._album_tracks is None:
            self._album_tracks = {}
            for track in self.catalog.tracks.values():
                self._album_tracks.setdefault(track.album_id, []).append(track)
        return self._album_tracks.get(album_id, [])

    def build(
        self,
        context: RecommendationContext,
        candidate: Candidate,
        as_of: datetime,
    ) -> FeatureVector:
        as_of = _aware(as_of)
        features = FeatureVector()
        track = self.catalog.tracks.get(candidate.track_id)
        events = self._events_at.get(as_of)
        if events is None:
            events = self._events_at[as_of] = [
                event for event in self.events if _aware(event.occurred_at) <= as_of
            ]
        self._user(features, as_of)
        self._track(features, candidate.track_id, as_of, events)
        self._user_track(features, context, candidate.track_id, as_of, events)
        self._user_artist(features, context, track.artist_id if track else None, as_of, events)
        self._similarity(features, context, candidate, track, as_of, events)
        session_tracks = self.catalog.session_track_ids
        self._session(features, context, candidate, track, as_of, events, session_tracks)
        self._context(features, context, as_of, session_tracks)
        self._discovery(features, context, candidate, as_of, events)
        self._provenance(features, candidate)
        return features

    def _history(self, state, as_of: datetime) -> tuple[int, int, datetime | None]:
        if state is None or (state.last_played_at and _aware(state.last_played_at) > as_of):
            return 0, 0, None
        return state.play_count, state.total_play_ms, state.last_played_at

    def _states_for_track(self, track_id: UUID) -> dict[UUID, object]:
        return {
            user_id: per_user[track_id]
            for user_id, per_user in self.catalog.all_user_tracks.items()
            if track_id in per_user
        }

    def _user(self, features: FeatureVector, as_of: datetime) -> None:
        values = self._user_at.get(as_of)
        if values is None:
            values = self._user_at[as_of] = self._user_values(as_of)
        for name, value, available in values:
            features.set(name, value, available=available)

    def _user_values(self, as_of: datetime) -> list[tuple[str, float, bool]]:
        history = []
        for track_id, state in self.catalog.user_tracks.items():
            if state.last_played_at is not None and _aware(state.last_played_at) > as_of:
                continue
            play_count, _total_ms, last_played = self._history(state, as_of)
            history.append((track_id, play_count, last_played, bool(state.is_favorite)))
        total_plays = sum(play_count for _track_id, play_count, _last, _favorite in history)
        unique_tracks = len(history)
        unique_artists = len({
            self.catalog.tracks[track_id].artist_id
            for track_id, _plays, _last, _favorite in history
            if track_id in self.catalog.tracks and self.catalog.tracks[track_id].artist_id
        })
        unique_albums = len({
            self.catalog.tracks[track_id].album_id
            for track_id, _plays, _last, _favorite in history
            if track_id in self.catalog.tracks and self.catalog.tracks[track_id].album_id
        })
        favorites = sum(1 for _track_id, _plays, _last, favorite in history if favorite)
        fav_artists = sum(1 for state in self.catalog.user_artists.values() if state.is_favorite)
        played_days = {
            _aware(last_played).date()
            for _track_id, _plays, last_played, _favorite in history
            if last_played is not None
        }
        return [
            ("user.totalPlays", math.log1p(total_plays), True),
            ("user.uniqueTracks", math.log1p(unique_tracks), True),
            ("user.uniqueArtists", math.log1p(unique_artists), True),
            ("user.uniqueAlbums", math.log1p(unique_albums), True),
            ("user.favoriteTracks", float(favorites), True),
            ("user.favoriteArtists", float(fav_artists), True),
            ("user.activeDays", float(len(played_days)), True),
            ("user.accountAgeDays", 0.0, False),
            ("user.activityRate", total_plays / max(1, len(played_days) or 1), True),
            ("user.tasteStrength", min(1.0, 1.0 - math.exp(-unique_tracks / 25.0)), True),
        ]

    def _track(self, features: FeatureVector, track_id, as_of: datetime, events: list[ListeningEvent]) -> None:
        track = self.catalog.tracks.get(track_id)
        plays = 0
        users: set = set()
        favorites = 0
        plays_7 = plays_30 = plays_90 = 0
        for user_id, state in self._states_for_track(track_id).items():
            if state.last_played_at is not None and _aware(state.last_played_at) > as_of:
                continue
            play_count, _total_ms, last_played = self._history(state, as_of)
            if play_count > 0 or last_played is not None:
                plays += play_count
                users.add(user_id)
            if state.is_favorite:
                favorites += 1
        for event in self._track_events(track_id, as_of, events):
            age = as_of - _aware(event.occurred_at)
            if event.event_type in {ListeningEventType.PLAY_START, ListeningEventType.PLAY_COMPLETE, ListeningEventType.REPLAY}:
                if age <= timedelta(days=7):
                    plays_7 += 1
                if age <= timedelta(days=30):
                    plays_30 += 1
                if age <= timedelta(days=90):
                    plays_90 += 1
        artist_plays = 0
        album_plays = 0
        if track and track.artist_id:
            artist_plays = self._total_plays(
                "artist", track.artist_id, self._tracks_for_artist(track.artist_id), as_of
            )
        if track and track.album_id:
            album_plays = self._total_plays(
                "album", track.album_id, self._tracks_for_album(track.album_id), as_of
            )
        features.set("track.globalPlayCount", math.log1p(plays))
        features.set("track.uniqueUsers", math.log1p(len(users)))
        features.set("track.favoriteCount", math.log1p(favorites))
        features.set("track.plays7d", float(plays_7), available=bool(events))
        features.set("track.plays30d", float(plays_30), available=bool(events))
        features.set("track.plays90d", float(plays_90), available=bool(events))
        features.set("track.ageDays", 0.0, available=False)
        features.set("track.durationMs", float(track.duration_ms or 0) if track else 0.0, available=track is not None)
        features.set("track.year", float(track.year or 0) if track else 0.0, available=bool(track and track.year))
        features.set("track.artistPopularity", math.log1p(artist_plays))
        features.set("track.albumPopularity", math.log1p(album_plays))

    def _user_track(
        self,
        features: FeatureVector,
        context: RecommendationContext,
        track_id,
        as_of: datetime,
        events: list[ListeningEvent],
    ) -> None:
        state = self.catalog.user_tracks.get(track_id)
        if state and state.last_played_at and _aware(state.last_played_at) > as_of:
            state = None
        play_count, total_ms, last_played = self._history(state, as_of)
        favorite = bool(state and state.is_favorite)
        days = None
        if last_played is not None:
            days = max(0.0, (as_of - _aware(last_played)).total_seconds() / 86400.0)
        user_events = [
            event for event in self._track_events(track_id, as_of, events) if event.user_id == context.user_id
        ]
        skips = sum(1 for event in user_events if event.event_type is ListeningEventType.SKIP)
        plays = sum(
            1
            for event in user_events
            if event.event_type in {ListeningEventType.PLAY_START, ListeningEventType.PLAY_COMPLETE, ListeningEventType.REPLAY}
        )
        completes = sum(1 for event in user_events if event.event_type is ListeningEventType.PLAY_COMPLETE)
        recent = sum(1 for event in user_events if as_of - _aware(event.occurred_at) <= timedelta(days=14))
        track = self.catalog.tracks.get(track_id)
        duration = track.duration_ms if track else None
        completion = 0.0
        if duration and total_ms:
            completion = min(1.0, total_ms / max(duration, 1))
        elif plays:
            completion = completes / plays
        features.set("userTrack.playCount", float(play_count))
        features.set("userTrack.totalPlayMs", float(total_ms))
        features.set("userTrack.completionRate", completion, available=bool(duration or plays))
        features.set("userTrack.skipRate", skips / max(1, skips + plays), available=bool(user_events))
        features.set("userTrack.favorite", 1.0 if favorite else 0.0)
        features.set("userTrack.lastPlayedAt", _aware(last_played).timestamp() if last_played else 0.0, available=last_played is not None)
        features.set("userTrack.daysSinceLastPlay", float(days or 0.0), available=days is not None)
        features.set("userTrack.recentPlayCount", float(recent), available=bool(user_events))

    def _user_artist(self, features: FeatureVector, context, artist_id, as_of: datetime, events: list[ListeningEvent]) -> None:
        state = self.catalog.user_artists.get(artist_id) if artist_id else None
        if state and state.last_played_at and _aware(state.last_played_at) > as_of:
            state = None
        artist_tracks = self._tracks_for_artist(artist_id) if artist_id else []
        played = []
        for track in artist_tracks:
            count, total_ms, last_played = self._history(self.catalog.user_tracks.get(track.id), as_of)
            if count > 0 or last_played is not None:
                played.append((count, total_ms, last_played))
        play_count = state.play_count if state else sum(count for count, _total, _last in played)
        total_ms = sum(total for _count, total, _last in played)
        favorite = bool(state and state.is_favorite)
        last = state.last_played_at if state else None
        days = (as_of - _aware(last)).total_seconds() / 86400.0 if last else None
        skips = sum(
            1
            for track in artist_tracks
            for event in self._track_events(track.id, as_of, events)
            if event.user_id == context.user_id and event.event_type is ListeningEventType.SKIP
        )
        plays = sum(count for count, _total, _last in played)
        affinity = 0.0
        if favorite:
            affinity += 0.4
        affinity += min(0.3, math.log1p(play_count) / 5.0)
        if days is not None:
            affinity += max(0.0, 0.2 - days / 365.0)
        if plays:
            affinity += min(0.1, plays / 50.0)
        features.set("userArtist.playCount", float(play_count), available=artist_id is not None)
        features.set("userArtist.uniqueTracksPlayed", float(len(played)), available=artist_id is not None)
        features.set("userArtist.totalPlayMs", float(total_ms), available=artist_id is not None)
        features.set("userArtist.completionRate", 0.0, available=False)
        features.set("userArtist.skipRate", skips / max(1, skips + plays), available=bool(events) and artist_id is not None)
        features.set(
            "userArtist.favorite",
            1.0 if favorite else 0.0,
            available=artist_id is not None,
        )
        features.set("userArtist.lastPlayedAt", _aware(last).timestamp() if last else 0.0, available=last is not None)
        features.set("userArtist.daysSinceLastPlay", float(days or 0.0), available=days is not None)
        features.set("userArtist.affinity", min(1.0, affinity), available=artist_id is not None)

    def _similarity(
        self,
        features: FeatureVector,
        context,
        candidate: Candidate,
        track,
        as_of: datetime,
        events: list[ListeningEvent],
    ) -> None:
        audio = candidate.source_scores.get(AUDIO_SIMILARITY)
        seed_audio = None
        cand_audio = self.catalog.audio_embeddings.get(track.id) if track else None
        seed_track_id = context.seed_track_id or context.current_track_id
        if seed_track_id:
            seed_audio = self.catalog.audio_embeddings.get(seed_track_id)
        if audio is None and seed_audio and cand_audio:
            audio = cosine(seed_audio, cand_audio)
        features.set("audioSimilarity", audio or 0.0, available=audio is not None)

        metadata_signals = dict(candidate.feature_scores)
        seed = self.catalog.tracks.get(seed_track_id)
        if track and context.query:
            for name, value in metadata_query_signals(
                context.query,
                track,
                self.catalog,
            ).items():
                metadata_signals.setdefault(name, value)
        elif seed and track:
            from jellyfy_sr.candidates.metadata import metadata_similarity_signals

            for name, value in metadata_similarity_signals(seed, track, self.catalog).items():
                metadata_signals.setdefault(name, value)
        if track and context.seed_artist_id and track.artist_id:
            metadata_signals.setdefault(
                "artistIdentitySimilarity",
                float(context.seed_artist_id == track.artist_id),
            )
            left = self.catalog.artists.get(context.seed_artist_id)
            right = self.catalog.artists.get(track.artist_id)
            if left and right:
                metadata_signals.setdefault(
                    "artistSimilarity",
                    jaccard(
                        {value.casefold() for value in (*left.genres, *left.tags)},
                        {value.casefold() for value in (*right.genres, *right.tags)},
                    ),
                )
        seed_album_id = context.seed_album_id or (seed.album_id if seed else None)
        if track and seed_album_id and track.album_id:
            metadata_signals.setdefault(
                "albumSimilarity",
                float(seed_album_id == track.album_id),
            )

        for feature_name in SIGNAL_FEATURES:
            value = metadata_signals.get(feature_name)
            features.set(feature_name, value or 0.0, available=value is not None)

        content = self.catalog.metadata_embeddings
        long_taste = candidate.source_scores.get(TASTE)
        if long_taste is None and track and track.id in content:
            reconstructed = self._reconstruct_taste(as_of, recent=False)
            if reconstructed is not None:
                long_taste = cosine(reconstructed, content[track.id])
        recent_taste = None
        if track and track.id in content:
            reconstructed_recent = self._reconstruct_taste(as_of, recent=True)
            if reconstructed_recent is not None:
                recent_taste = cosine(reconstructed_recent, content[track.id])
        features.set("longTermTasteSimilarity", long_taste or 0.0, available=long_taste is not None)
        features.set("recentTasteSimilarity", (recent_taste if recent_taste is not None else long_taste) or 0.0, available=(recent_taste if recent_taste is not None else long_taste) is not None)

    def _reconstruct_taste(
        self,
        as_of: datetime,
        *,
        recent: bool,
    ) -> tuple[float, ...] | None:
        key = (as_of, recent)
        if key not in self._taste_at:
            self._taste_at[key] = self._build_taste(as_of, recent=recent)
        return self._taste_at[key]

    def _build_taste(
        self,
        as_of: datetime,
        *,
        recent: bool,
    ) -> tuple[float, ...] | None:
        from jellyfy_sr.embeddings.taste import state_weight, taste_vector

        content = self.catalog.metadata_embeddings
        if not content:
            return None
        states = []
        for track_id, state in self.catalog.user_tracks.items():
            if state.last_played_at is not None and _aware(state.last_played_at) > as_of:
                continue
            play_count, total_play_ms, last_played = self._history(state, as_of)
            weight = state_weight(
                is_favorite=state.is_favorite,
                play_count=play_count,
                total_play_ms=total_play_ms,
            )
            if weight <= 0:
                continue
            states.append((track_id, weight, last_played))
        vector = taste_vector(
            states,
            content,
            recent_n=self.catalog.recent_taste_window if recent else None,
            as_of=as_of,
            half_life_days=(
                self.catalog.recent_taste_half_life_days
                if recent
                else self.catalog.long_taste_half_life_days
            ),
        )
        return tuple(float(value) for value in vector) if vector is not None else None

    def _session(
        self,
        features: FeatureVector,
        context,
        candidate: Candidate,
        track,
        as_of: datetime,
        events: list[ListeningEvent],
        session_tracks: list[UUID],
    ) -> None:
        session_sim = candidate.source_scores.get(SESSION)
        available = session_sim is not None or bool(session_tracks)
        if session_sim is None and session_tracks and track:
            session_sim = self._session_embedding_similarity(track.id, session_tracks)
            if session_sim is None:
                seed = self.catalog.tracks.get(session_tracks[0])
                if seed:
                    session_sim = 0.55 if seed.artist_id and seed.artist_id == track.artist_id else jaccard(
                        {g.lower() for g in seed.genres}, {g.lower() for g in track.genres}
                    )
        features.set("sessionSimilarity", session_sim or 0.0, available=available)
        prev = session_tracks[0] if session_tracks else context.current_track_id
        prev_track = self.catalog.tracks.get(prev) if prev else None
        prev_sim = 0.0
        prev_avail = False
        if prev_track and track:
            prev_avail = True
            prev_audio = self.catalog.audio_embeddings.get(prev_track.id)
            cand_audio = self.catalog.audio_embeddings.get(track.id)
            prev_meta = self.catalog.metadata_embeddings.get(prev_track.id)
            cand_meta = self.catalog.metadata_embeddings.get(track.id)
            if prev_audio and cand_audio:
                prev_sim = cosine(prev_audio, cand_audio)
            elif prev_meta and cand_meta:
                prev_sim = cosine(prev_meta, cand_meta)
            else:
                prev_sim = 1.0 if prev_track.artist_id and prev_track.artist_id == track.artist_id else jaccard(
                    set(prev_track.genres), set(track.genres)
                )
        features.set("previousTrackSimilarity", prev_sim, available=prev_avail)
        features.set(
            "artistContinuity",
            1.0 if prev_track and track and prev_track.artist_id == track.artist_id else 0.0,
            available=prev_track is not None,
        )
        features.set(
            "genreContinuity",
            jaccard(set(prev_track.genres), set(track.genres)) if prev_track and track else 0.0,
            available=prev_track is not None,
        )
        stats = self._cached_session_stats(context, as_of, events)
        tracks_played = stats["tracks"] or float(len(session_tracks))
        features.set("sessionPosition", tracks_played)
        features.set("sessionDuration", stats["duration_min"], available=stats["duration_available"])
        features.set("tracksPlayedThisSession", tracks_played)
        features.set("recentSessionSkipRate", stats["skip_rate"], available=stats["rates_available"])
        features.set("recentSessionCompletionRate", stats["completion_rate"], available=stats["rates_available"])

    def _session_embedding_similarity(
        self, track_id, session_track_ids: list[UUID] | None = None
    ) -> float | None:
        content = self.catalog.metadata_embeddings
        audio = self.catalog.audio_embeddings
        candidate_vec = content.get(track_id) if content else None
        if candidate_vec is None and audio:
            candidate_vec = audio.get(track_id)
            content = audio
        if not content or candidate_vec is None:
            return None
        if session_track_ids is None:
            session_track_ids = self.catalog.session_track_ids
        seeds = [content[item] for item in session_track_ids if item in content]
        if not seeds:
            return None
        from jellyfy_sr.embeddings.vector import weighted_mean

        centroid = weighted_mean(seeds, [1.0] * len(seeds))
        if centroid is None:
            return None
        return cosine(tuple(float(value) for value in centroid), candidate_vec)

    def _cached_session_stats(
        self, context: RecommendationContext, as_of: datetime, events: list[ListeningEvent]
    ) -> dict[str, float | bool]:
        key = (as_of, context.user_id, context.session_id)
        if key not in self._session_stats:
            self._session_stats[key] = self._session_event_stats(context, as_of, events)
        return self._session_stats[key]

    def _session_event_stats(
        self,
        context: RecommendationContext,
        as_of: datetime,
        events: list[ListeningEvent],
    ) -> dict[str, float | bool]:
        empty = {
            "tracks": 0.0,
            "duration_min": 0.0,
            "duration_available": False,
            "skip_rate": 0.0,
            "completion_rate": 0.0,
            "rates_available": False,
        }
        if context.session_id is None:
            return empty
        rows = [
            event
            for event in events
            if event.user_id == context.user_id and event.session_id == context.session_id
        ]
        if not rows:
            return empty
        times = [_aware(event.occurred_at) for event in rows]
        duration = max(0.0, (max(times) - min(times)).total_seconds() / 60.0)
        skips = sum(1 for event in rows if event.event_type is ListeningEventType.SKIP)
        completes = sum(1 for event in rows if event.event_type is ListeningEventType.PLAY_COMPLETE)
        plays = sum(
            1
            for event in rows
            if event.event_type in {ListeningEventType.PLAY_START, ListeningEventType.PLAY_COMPLETE, ListeningEventType.REPLAY}
        )
        tracks = {event.track_id for event in rows}
        return {
            "tracks": float(len(tracks)),
            "duration_min": duration,
            "duration_available": True,
            "skip_rate": skips / max(1, skips + plays),
            "completion_rate": completes / max(1, plays),
            "rates_available": bool(skips or plays),
        }

    def _context(
        self,
        features: FeatureVector,
        context: RecommendationContext,
        as_of: datetime,
        session_track_ids: list[UUID],
    ) -> None:
        hour = as_of.hour
        bucket = 0 if hour < 6 else 1 if hour < 12 else 2 if hour < 18 else 3
        features.set("hourOfDay", float(hour))
        features.set("hourBucket", float(bucket))
        features.set("dayOfWeek", float(as_of.weekday()))
        features.set("isWeekend", 1.0 if as_of.weekday() >= 5 else 0.0)
        features.set("recommendationType", _SURFACE_INDEX.get(context.surface, 0.0))
        features.set("sessionLength", float(len(session_track_ids)))
        features.set("queuePosition", 0.0, available=False)

    def _discovery(self, features: FeatureVector, context, candidate: Candidate, as_of: datetime, events: list[ListeningEvent]) -> None:
        state = self.catalog.user_tracks.get(candidate.track_id)
        if state and state.last_played_at and _aware(state.last_played_at) > as_of:
            state = None
        user_plays, _total_ms, last_played = self._history(state, as_of)
        listeners = 0
        for listener_state in self._states_for_track(candidate.track_id).values():
            count, _total, last = self._history(listener_state, as_of)
            if count > 0 or last is not None:
                listeners += 1
        novelty = 1.0 / (1.0 + user_plays)
        uncertainty = 1.0 / (1.0 + listeners)
        explore = candidate.source_scores.get(EXPLORATION, novelty * uncertainty)
        features.set("novelty", novelty)
        features.set("userExposure", float(user_plays))
        track = self.catalog.tracks.get(candidate.track_id)
        artist_exp = 0
        album_exp = 0
        if track and track.artist_id:
            artist_exp = self._total_plays(
                "artist", track.artist_id, self._tracks_for_artist(track.artist_id), as_of
            )
        if track and track.album_id:
            album_exp = self._total_plays(
                "album", track.album_id, self._tracks_for_album(track.album_id), as_of
            )
        features.set("artistExposure", float(artist_exp))
        features.set("albumExposure", float(album_exp))
        days = None
        if last_played:
            days = (as_of - _aware(last_played)).total_seconds() / 86400.0
        features.set("daysSinceLastExposure", float(days or 0.0), available=days is not None)
        features.set("uncertainty", uncertainty)
        features.set("explorationValue", float(explore))

    def _provenance(self, features: FeatureVector, candidate: Candidate) -> None:
        features.set("sourceCount", float(len(candidate.sources)))
        features.set("fromPersonal", 1.0 if PERSONAL in candidate.sources else 0.0)
        features.set("fromArtist", 1.0 if ARTIST_SIMILARITY in candidate.sources else 0.0)
        features.set("fromMetadata", 1.0 if METADATA in candidate.sources else 0.0)
        features.set("fromAudio", 1.0 if AUDIO_SIMILARITY in candidate.sources else 0.0)
        features.set("fromTaste", 1.0 if TASTE in candidate.sources else 0.0)
        features.set("fromSession", 1.0 if SESSION in candidate.sources else 0.0)
        features.set("fromExploration", 1.0 if EXPLORATION in candidate.sources else 0.0)
        ranks = list(candidate.source_ranks.values())
        percentiles = list(candidate.source_percentiles.values())
        features.set("bestGeneratorRank", float(min(ranks)) if ranks else 0.0, available=bool(ranks))
        features.set("averageGeneratorPercentile", sum(percentiles) / len(percentiles) if percentiles else 0.0, available=bool(percentiles))
        features.set("generatorAgreement", min(1.0, len(candidate.sources) / 8.0))
