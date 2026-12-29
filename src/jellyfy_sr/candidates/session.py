"""C7 Session — what fits what the user is listening to right now."""

from __future__ import annotations

from collections import Counter

from jellyfy_sr.candidates.catalog import CatalogSnapshot, cosine, jaccard
from jellyfy_sr.domain.candidate import SESSION, Candidate, RecommendationContext, attach_ranks, scored


class SessionGenerator:
    name = SESSION

    def generate(
        self, context: RecommendationContext, limit: int, catalog: CatalogSnapshot
    ) -> list[Candidate]:
        radio = catalog.radio_seed_ids(context.seed_artist_id, context.seed_album_id)
        history = list(catalog.session_track_ids)
        if context.current_track_id:
            history = [context.current_track_id, *[tid for tid in history if tid != context.current_track_id]]
        if context.seed_track_id and context.seed_track_id not in history:
            history.insert(0, context.seed_track_id)
        # For a radio the chosen artist or album leads, not earlier listening.
        seed_ids = radio or history
        seeds = [catalog.tracks[track_id] for track_id in seed_ids if track_id in catalog.tracks]
        if not seeds:
            return []

        artists = {track.artist_id for track in seeds if track.artist_id}
        genres: Counter[str] = Counter()
        for track in seeds:
            genres.update(genre.lower() for genre in track.genres)
        genre_set = {genre for genre, _ in genres.most_common(10)}
        # A radio's own artist or album tracks stay eligible.
        seed_ids_set = set(history) if radio else {track.id for track in seeds}

        content = catalog.metadata_embeddings or catalog.audio_embeddings
        seed_vectors = [content[track.id] for track in seeds if content and track.id in content]
        centroid = None
        if seed_vectors:
            from jellyfy_sr.embeddings.vector import weighted_mean

            centroid = weighted_mean(seed_vectors, [1.0] * len(seed_vectors))

        candidates: list[Candidate] = []
        for track in catalog.tracks.values():
            if track.id in seed_ids_set:
                continue
            artist_hit = 0.55 if track.artist_id in artists else 0.0
            genre_hit = 0.45 * jaccard(genre_set, {genre.lower() for genre in track.genres})
            embed_hit = 0.0
            if centroid is not None and content and track.id in content:
                embed_hit = 0.50 * max(0.0, cosine(tuple(float(value) for value in centroid), content[track.id]))
            score = artist_hit + genre_hit + embed_hit
            if score > 0:
                candidates.append(scored(track.id, SESSION, score))
        return attach_ranks(candidates, SESSION)[:limit]
