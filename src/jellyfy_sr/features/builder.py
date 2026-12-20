"""Point-in-time FeatureBuilder shared by inference and later training."""

from __future__ import annotations

import math
from collections import defaultdict
from datetime import datetime, timedelta, timezone

from jellyfy_sr.candidates.catalog import CatalogSnapshot, cosine, jaccard, tokenize
from jellyfy_sr.db.models import ListeningEvent
from jellyfy_sr.domain.candidate import (
    ARTIST_SIMILARITY,
    AUDIO_SIMILARITY,
    COLLABORATIVE,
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
    def __init__(self, catalog: CatalogSnapshot, events: list[ListeningEvent] | None = None) -> None:
        self.catalog = catalog
        self.events = events or []

    def build(
        self,
        context: RecommendationContext,
        candidate: Candidate,
        as_of: datetime,
    ) -> FeatureVector:
        as_of = _aware(as_of)
        features = FeatureVector()
        track = self.catalog.tracks.get(candidate.track_id)
        events = [event for event in self.events if _aware(event.occurred_at) <= as_of]
        self._user(features, context, as_of, events)
        self._track(features, candidate.track_id, as_of, events)
        self._user_track(features, context, candidate.track_id, as_of, events)
        self._user_artist(features, context, track.artist_id if track else None, as_of, events)
        self._similarity(features, context, candidate, track, as_of)
        self._session(features, context, candidate, track, as_of)
        self._context(features, context, as_of)
        self._discovery(features, context, candidate, as_of, events)
        self._provenance(features, candidate)
        return features

    def _user(self, features: FeatureVector, context: RecommendationContext, as_of: datetime, events: list[ListeningEvent]) -> None:
        states = [
            state
            for state in self.catalog.user_tracks.values()
            if state.last_played_at is None or _aware(state.last_played_at) <= as_of
        ]
        total_plays = sum(state.play_count for state in states)
        unique_tracks = len(states)
        unique_artists = len({
            self.catalog.tracks[state.track_id].artist_id
            for state in states
            if state.track_id in self.catalog.tracks and self.catalog.tracks[state.track_id].artist_id
        })
        unique_albums = len({
            self.catalog.tracks[state.track_id].album_id
            for state in states
            if state.track_id in self.catalog.tracks and self.catalog.tracks[state.track_id].album_id
        })
        favorites = sum(1 for state in states if state.is_favorite)
        fav_artists = sum(1 for state in self.catalog.user_artists.values() if state.is_favorite)
        played_days = {
            _aware(state.last_played_at).date()
            for state in states
            if state.last_played_at is not None
        }
        features.set("user.totalPlays", math.log1p(total_plays))
        features.set("user.uniqueTracks", math.log1p(unique_tracks))
        features.set("user.uniqueArtists", math.log1p(unique_artists))
        features.set("user.uniqueAlbums", math.log1p(unique_albums))
        features.set("user.favoriteTracks", float(favorites))
        features.set("user.favoriteArtists", float(fav_artists))
        features.set("user.activeDays", float(len(played_days)))
        features.set("user.accountAgeDays", 0.0, available=False)
        features.set("user.activityRate", total_plays / max(1, len(played_days) or 1))
        features.set("user.tasteStrength", min(1.0, 1.0 - math.exp(-unique_tracks / 25.0)))

    def _track(self, features: FeatureVector, track_id, as_of: datetime, events: list[ListeningEvent]) -> None:
        track = self.catalog.tracks.get(track_id)
        plays = 0
        users: set = set()
        favorites = 0
        plays_7 = plays_30 = plays_90 = 0
        for user_id, per_user in self.catalog.all_user_tracks.items():
            state = per_user.get(track_id)
            if state is None:
                continue
            if state.last_played_at and _aware(state.last_played_at) > as_of:
                continue
            plays += state.play_count
            users.add(user_id)
            if state.is_favorite:
                favorites += 1
        for event in events:
            if event.track_id != track_id:
                continue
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
            for other in self.catalog.tracks_for_artist(track.artist_id):
                for per_user in self.catalog.all_user_tracks.values():
                    state = per_user.get(other.id)
                    if state and (state.last_played_at is None or _aware(state.last_played_at) <= as_of):
                        artist_plays += state.play_count
        if track and track.album_id:
            for other in self.catalog.tracks_for_album(track.album_id):
                for per_user in self.catalog.all_user_tracks.values():
                    state = per_user.get(other.id)
                    if state and (state.last_played_at is None or _aware(state.last_played_at) <= as_of):
                        album_plays += state.play_count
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
        play_count = state.play_count if state else 0
        total_ms = state.total_play_ms if state else 0
        favorite = bool(state and state.is_favorite)
        last_played = state.last_played_at if state else None
        days = None
        if last_played is not None:
            days = max(0.0, (as_of - _aware(last_played)).total_seconds() / 86400.0)
        user_events = [event for event in events if event.user_id == context.user_id and event.track_id == track_id]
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
        artist_tracks = self.catalog.tracks_for_artist(artist_id) if artist_id else []
        played = [
            self.catalog.user_tracks[track.id]
            for track in artist_tracks
            if track.id in self.catalog.user_tracks
            and (
                self.catalog.user_tracks[track.id].last_played_at is None
                or _aware(self.catalog.user_tracks[track.id].last_played_at) <= as_of
            )
        ]
        play_count = state.play_count if state else sum(item.play_count for item in played)
        total_ms = sum(item.total_play_ms for item in played)
        favorite = bool(state and state.is_favorite)
        last = state.last_played_at if state else None
        days = (as_of - _aware(last)).total_seconds() / 86400.0 if last else None
        skips = sum(
            1
            for event in events
            if event.user_id == context.user_id
            and event.event_type is ListeningEventType.SKIP
            and event.track_id in {track.id for track in artist_tracks}
        )
        plays = sum(item.play_count for item in played)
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
        features.set("userArtist.favorite", 1.0 if favorite else 0.0, available=artist_id is not None)
        features.set("userArtist.lastPlayedAt", _aware(last).timestamp() if last else 0.0, available=last is not None)
        features.set("userArtist.daysSinceLastPlay", float(days or 0.0), available=days is not None)
        features.set("userArtist.affinity", min(1.0, affinity), available=artist_id is not None)

    def _similarity(self, features: FeatureVector, context, candidate: Candidate, track, as_of: datetime) -> None:
        audio = candidate.source_percentiles.get(AUDIO_SIMILARITY)
        seed_audio = None
        cand_audio = self.catalog.audio_embeddings.get(track.id) if track else None
        if context.seed_track_id:
            seed_audio = self.catalog.audio_embeddings.get(context.seed_track_id)
        if audio is None and seed_audio and cand_audio:
            audio = cosine(seed_audio, cand_audio)
        features.set("audioSimilarity", audio or 0.0, available=audio is not None)
        self._audio_components(features, seed_audio, cand_audio)

        meta = candidate.source_percentiles.get(METADATA)
        if meta is None and track and context.query:
            artist_name = ""
            if track.artist_id and track.artist_id in self.catalog.artists:
                artist_name = self.catalog.artists[track.artist_id].name
            meta = jaccard(
                tokenize(context.query),
                tokenize(track.title, artist_name, *(track.genres or ()), *(track.tags or ())),
            )
        if meta is None and track:
            seed_meta = self.catalog.metadata_embeddings.get(context.seed_track_id) if context.seed_track_id else None
            cand_meta = self.catalog.metadata_embeddings.get(track.id)
            if seed_meta and cand_meta:
                meta = cosine(seed_meta, cand_meta)
        features.set("metadataSimilarity", meta or 0.0, available=meta is not None)
        artist = candidate.source_percentiles.get(ARTIST_SIMILARITY)
        if artist is None and track and context.seed_track_id and context.seed_track_id in self.catalog.tracks:
            seed = self.catalog.tracks[context.seed_track_id]
            if seed.artist_id and track.artist_id and seed.artist_id in self.catalog.artists and track.artist_id in self.catalog.artists:
                left = self.catalog.artists[seed.artist_id]
                right = self.catalog.artists[track.artist_id]
                artist = jaccard(set(left.genres) | set(left.tags), set(right.genres) | set(right.tags))
        features.set("artistSimilarity", artist or 0.0, available=artist is not None)
        album = 1.0 if track and context.seed_album_id and track.album_id == context.seed_album_id else None
        features.set("albumSimilarity", album or 0.0, available=album is not None)
        cf = candidate.source_percentiles.get(COLLABORATIVE)
        if cf is None and track and track.id in self.catalog.collaborative_embeddings:
            track_cf = self.catalog.collaborative_embeddings[track.id]
            if self.catalog.user_cf:
                cf = cosine(self.catalog.user_cf, track_cf)
            elif context.seed_track_id and context.seed_track_id in self.catalog.collaborative_embeddings:
                cf = cosine(self.catalog.collaborative_embeddings[context.seed_track_id], track_cf)
        features.set("trackCFSimilarity", cf or 0.0, available=cf is not None)
        features.set("artistCFSimilarity", cf or 0.0, available=cf is not None)
        features.set("userCFSimilarity", cf or 0.0, available=cf is not None)

        content = self.catalog.track_taste_embeddings or self.catalog.metadata_embeddings
        long_taste = candidate.source_percentiles.get(TASTE)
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

    def _audio_components(self, features: FeatureVector, seed_audio, cand_audio) -> None:
        from jellyfy_sr.embeddings.audio import IDX_ENERGY, IDX_TEMPO

        if seed_audio and cand_audio and len(seed_audio) > IDX_TEMPO and len(cand_audio) > IDX_TEMPO:
            energy = 1.0 - abs(seed_audio[IDX_ENERGY] - cand_audio[IDX_ENERGY])
            tempo = 1.0 - abs(seed_audio[IDX_TEMPO] - cand_audio[IDX_TEMPO])
            timbre = cosine(seed_audio[:40], cand_audio[:40]) if len(seed_audio) >= 40 and len(cand_audio) >= 40 else None
            features.set("audioEnergySimilarity", max(0.0, energy), available=True)
            features.set("audioTempoSimilarity", max(0.0, tempo), available=True)
            features.set("audioTimbreSimilarity", timbre or 0.0, available=timbre is not None)
        else:
            features.set("audioTempoSimilarity", 0.0, available=False)
            features.set("audioEnergySimilarity", 0.0, available=False)
            features.set("audioTimbreSimilarity", 0.0, available=False)
        features.set("audioDanceabilitySimilarity", 0.0, available=False)
        features.set("audioValenceSimilarity", 0.0, available=False)
        features.set("audioInstrumentationSimilarity", 0.0, available=False)

    def _reconstruct_taste(self, as_of: datetime, *, recent: bool) -> tuple[float, ...] | None:
        from jellyfy_sr.embeddings.taste import DEFAULT_RECENT_WINDOW, state_weight, taste_vector

        content = self.catalog.track_taste_embeddings or self.catalog.metadata_embeddings
        if not content:
            return None
        states = []
        for state in self.catalog.user_tracks.values():
            if state.last_played_at is not None and _aware(state.last_played_at) > as_of:
                continue
            weight = state_weight(
                is_favorite=state.is_favorite,
                play_count=state.play_count,
                total_play_ms=state.total_play_ms,
            )
            if weight <= 0:
                continue
            states.append((state.track_id, weight, state.last_played_at))
        vector = taste_vector(states, content, recent_n=DEFAULT_RECENT_WINDOW if recent else None)
        return tuple(float(value) for value in vector) if vector is not None else None

    def _session(self, features: FeatureVector, context, candidate: Candidate, track, as_of: datetime) -> None:
        session_sim = candidate.source_percentiles.get(SESSION)
        available = session_sim is not None or bool(self.catalog.session_track_ids)
        if session_sim is None and self.catalog.session_track_ids and track:
            session_sim = self._session_embedding_similarity(track.id)
            if session_sim is None:
                seed = self.catalog.tracks.get(self.catalog.session_track_ids[0])
                if seed:
                    session_sim = 0.55 if seed.artist_id and seed.artist_id == track.artist_id else jaccard(
                        {g.lower() for g in seed.genres}, {g.lower() for g in track.genres}
                    )
        features.set("sessionSimilarity", session_sim or 0.0, available=available)
        prev = self.catalog.session_track_ids[0] if self.catalog.session_track_ids else context.current_track_id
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
        energy = None
        if prev_track and track:
            energy = self._energy_continuity(prev_track.id, track.id)
        features.set("energyContinuity", energy or 0.0, available=energy is not None)
        stats = self._session_event_stats(context, as_of)
        tracks_played = stats["tracks"] or float(len(self.catalog.session_track_ids))
        features.set("sessionPosition", tracks_played)
        features.set("sessionDuration", stats["duration_min"], available=stats["duration_available"])
        features.set("tracksPlayedThisSession", tracks_played)
        features.set("recentSessionSkipRate", stats["skip_rate"], available=stats["rates_available"])
        features.set("recentSessionCompletionRate", stats["completion_rate"], available=stats["rates_available"])

    def _session_embedding_similarity(self, track_id) -> float | None:
        content = self.catalog.metadata_embeddings or self.catalog.track_taste_embeddings
        audio = self.catalog.audio_embeddings
        candidate_vec = content.get(track_id) if content else None
        if candidate_vec is None and audio:
            candidate_vec = audio.get(track_id)
            content = audio
        if not content or candidate_vec is None:
            return None
        seeds = [content[item] for item in self.catalog.session_track_ids if item in content]
        if not seeds:
            return None
        from jellyfy_sr.embeddings.vector import weighted_mean

        centroid = weighted_mean(seeds, [1.0] * len(seeds))
        if centroid is None:
            return None
        return cosine(tuple(float(value) for value in centroid), candidate_vec)

    def _energy_continuity(self, previous_id, track_id) -> float | None:
        from jellyfy_sr.embeddings.audio import IDX_ENERGY

        previous = self.catalog.audio_embeddings.get(previous_id)
        current = self.catalog.audio_embeddings.get(track_id)
        if not previous or not current or len(previous) <= IDX_ENERGY or len(current) <= IDX_ENERGY:
            return None
        return max(0.0, 1.0 - abs(previous[IDX_ENERGY] - current[IDX_ENERGY]))

    def _session_event_stats(self, context: RecommendationContext, as_of: datetime) -> dict[str, float | bool]:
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
            for event in self.events
            if event.session_id == context.session_id and _aware(event.occurred_at) <= as_of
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

    def _context(self, features: FeatureVector, context: RecommendationContext, as_of: datetime) -> None:
        hour = as_of.hour
        bucket = 0 if hour < 6 else 1 if hour < 12 else 2 if hour < 18 else 3
        features.set("hourOfDay", float(hour))
        features.set("hourBucket", float(bucket))
        features.set("dayOfWeek", float(as_of.weekday()))
        features.set("isWeekend", 1.0 if as_of.weekday() >= 5 else 0.0)
        features.set("recommendationType", _SURFACE_INDEX.get(context.surface, 0.0))
        features.set("sessionLength", float(len(self.catalog.session_track_ids)))
        features.set("queuePosition", 0.0, available=False)

    def _discovery(self, features: FeatureVector, context, candidate: Candidate, as_of: datetime, events: list[ListeningEvent]) -> None:
        state = self.catalog.user_tracks.get(candidate.track_id)
        if state and state.last_played_at and _aware(state.last_played_at) > as_of:
            state = None
        user_plays = state.play_count if state else 0
        listeners = sum(1 for per_user in self.catalog.all_user_tracks.values() if candidate.track_id in per_user)
        novelty = 1.0 / (1.0 + user_plays)
        uncertainty = 1.0 / (1.0 + listeners)
        explore = candidate.source_percentiles.get(EXPLORATION, novelty * uncertainty)
        features.set("novelty", novelty)
        features.set("userExposure", float(user_plays))
        track = self.catalog.tracks.get(candidate.track_id)
        artist_exp = 0
        album_exp = 0
        if track and track.artist_id:
            artist_exp = sum(
                self.catalog.user_tracks[item.id].play_count
                for item in self.catalog.tracks_for_artist(track.artist_id)
                if item.id in self.catalog.user_tracks
            )
        if track and track.album_id:
            album_exp = sum(
                self.catalog.user_tracks[item.id].play_count
                for item in self.catalog.tracks_for_album(track.album_id)
                if item.id in self.catalog.user_tracks
            )
        features.set("artistExposure", float(artist_exp))
        features.set("albumExposure", float(album_exp))
        days = None
        if state and state.last_played_at:
            days = (as_of - _aware(state.last_played_at)).total_seconds() / 86400.0
        features.set("daysSinceLastExposure", float(days or 0.0), available=days is not None)
        features.set("uncertainty", uncertainty)
        features.set("explorationValue", float(explore))

    def _provenance(self, features: FeatureVector, candidate: Candidate) -> None:
        features.set("sourceCount", float(len(candidate.sources)))
        features.set("fromPersonal", 1.0 if PERSONAL in candidate.sources else 0.0)
        features.set("fromCF", 1.0 if COLLABORATIVE in candidate.sources else 0.0)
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
