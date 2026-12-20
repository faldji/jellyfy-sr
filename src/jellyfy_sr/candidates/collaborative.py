"""C2 Collaborative — track↔track, artist↔artist, user↔user with smoothing."""

from __future__ import annotations

import math
import uuid
from collections import defaultdict

from jellyfy_sr.candidates.catalog import CatalogSnapshot, cosine
from jellyfy_sr.domain.candidate import COLLABORATIVE, Candidate, RecommendationContext, attach_ranks, scored

ALPHA = 2.0


class CollaborativeGenerator:
    name = COLLABORATIVE

    def generate(
        self, context: RecommendationContext, limit: int, catalog: CatalogSnapshot
    ) -> list[Candidate]:
        seeds = _seed_tracks(context, catalog)
        if not seeds and not catalog.user_tracks:
            return []

        user_weights: dict[uuid.UUID, dict[uuid.UUID, float]] = {}
        track_users: dict[uuid.UUID, dict[uuid.UUID, float]] = defaultdict(dict)
        for user_id, tracks in catalog.all_user_tracks.items():
            weights: dict[uuid.UUID, float] = {}
            for track_id, state in tracks.items():
                weight = _interaction_weight(state.is_favorite, state.play_count, state.total_play_ms)
                if weight <= 0:
                    continue
                weights[track_id] = weight
                track_users[track_id][user_id] = weight
            if weights:
                user_weights[user_id] = weights

        n_users = max(1, len(user_weights))
        scores: dict[uuid.UUID, float] = defaultdict(float)

        seed_ids = seeds or [
            track_id
            for track_id, state in sorted(
                catalog.user_tracks.items(),
                key=lambda item: (item[1].is_favorite, item[1].play_count),
                reverse=True,
            )[:10]
        ]
        for seed in seed_ids:
            neighbors = track_users.get(seed, {})
            seed_count = sum(1 for weights in user_weights.values() if seed in weights)
            for other_id, other_users in track_users.items():
                if other_id == seed or other_id not in catalog.tracks:
                    continue
                shared = set(neighbors) & set(other_users)
                if not shared:
                    continue
                other_count = sum(1 for weights in user_weights.values() if other_id in weights)
                # Bayesian-smoothed P(other|seed); 1-2 shared users stay weak.
                association = (len(shared) + ALPHA) / (seed_count + 2 * ALPHA)
                popularity = (other_count + ALPHA) / (n_users + 2 * ALPHA)
                scores[other_id] += association * (1.0 - 0.5 * popularity)

        # User-user: similar listeners' tracks.
        me = catalog.all_user_tracks.get(context.user_id, catalog.user_tracks)
        my_vec = {track_id: _interaction_weight(s.is_favorite, s.play_count, s.total_play_ms) for track_id, s in me.items()}
        for other_user, other_tracks in user_weights.items():
            if other_user == context.user_id:
                continue
            sim = _cosine_sparse(my_vec, other_tracks)
            if sim < 0.05:
                continue
            for track_id, weight in other_tracks.items():
                if track_id in catalog.tracks:
                    scores[track_id] += 0.35 * sim * weight

        # Artist-artist via co-favorite/listen.
        artist_users: dict[uuid.UUID, set[uuid.UUID]] = defaultdict(set)
        for user_id, tracks in catalog.all_user_tracks.items():
            for state in tracks.values():
                track = catalog.tracks.get(state.track_id)
                if track and track.artist_id and (state.is_favorite or state.play_count > 0):
                    artist_users[track.artist_id].add(user_id)
        seed_artists = {catalog.tracks[sid].artist_id for sid in seed_ids if sid in catalog.tracks and catalog.tracks[sid].artist_id}
        seed_artists |= {artist_id for artist_id, state in catalog.user_artists.items() if state.is_favorite}
        for seed_artist in seed_artists:
            fans = artist_users.get(seed_artist, set())
            if not fans:
                continue
            for artist_id, other_fans in artist_users.items():
                if artist_id == seed_artist:
                    continue
                shared = len(fans & other_fans)
                if shared == 0:
                    continue
                assoc = (shared + ALPHA) / (len(fans) + 2 * ALPHA)
                for track in catalog.tracks_for_artist(artist_id):
                    scores[track.id] += 0.25 * assoc

        if catalog.user_cf and catalog.collaborative_embeddings:
            for track_id, vector in catalog.collaborative_embeddings.items():
                if track_id in catalog.tracks:
                    scores[track_id] += 0.55 * max(0.0, cosine(catalog.user_cf, vector))

        candidates = [scored(track_id, COLLABORATIVE, score) for track_id, score in scores.items() if score > 0]
        return attach_ranks(candidates, COLLABORATIVE)[:limit]


def _seed_tracks(context: RecommendationContext, catalog: CatalogSnapshot) -> list[uuid.UUID]:
    seeds: list[uuid.UUID] = []
    if context.seed_track_id and context.seed_track_id in catalog.tracks:
        seeds.append(context.seed_track_id)
    if context.current_track_id and context.current_track_id in catalog.tracks:
        seeds.append(context.current_track_id)
    if context.seed_album_id:
        seeds.extend(track.id for track in catalog.tracks_for_album(context.seed_album_id))
    if context.seed_artist_id:
        seeds.extend(track.id for track in catalog.tracks_for_artist(context.seed_artist_id)[:20])
    return list(dict.fromkeys(seeds))


def _interaction_weight(is_favorite: bool, play_count: int, total_play_ms: int) -> float:
    if is_favorite:
        base = 2.0
    elif play_count <= 0:
        return 0.0
    else:
        base = math.log1p(play_count)
    if total_play_ms and total_play_ms < 10_000:
        base *= 0.35
    return base


def _cosine_sparse(left: dict[uuid.UUID, float], right: dict[uuid.UUID, float]) -> float:
    if not left or not right:
        return 0.0
    dot = sum(left[key] * right[key] for key in left.keys() & right.keys())
    n1 = math.sqrt(sum(value * value for value in left.values()))
    n2 = math.sqrt(sum(value * value for value in right.values()))
    if n1 == 0.0 or n2 == 0.0:
        return 0.0
    return dot / (n1 * n2)
