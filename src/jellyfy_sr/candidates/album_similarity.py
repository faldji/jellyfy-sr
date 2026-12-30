"""Album-level similarity shared by the album radio generators and policy.

Raw audio cosine barely separates tracks (nearly everything scores ~0.9), so
similarity here is measured after removing the library mean.
"""

from __future__ import annotations

import uuid

import numpy as np

from jellyfy_sr.candidates.catalog import CatalogSnapshot


def seed_artist_ids(album_id: uuid.UUID, catalog: CatalogSnapshot) -> list[uuid.UUID]:
    return list(dict.fromkeys(t.artist_id for t in catalog.tracks_for_album(album_id) if t.artist_id))


def centered_similarities(album_id: uuid.UUID, catalog: CatalogSnapshot) -> dict[uuid.UUID, float]:
    """Cosine of every embedded track to the album, after mean-centering."""
    ids = [track_id for track_id in catalog.audio_embeddings if track_id in catalog.tracks]
    if not ids:
        return {}
    matrix = np.array([catalog.audio_embeddings[track_id] for track_id in ids], dtype=float)
    matrix -= matrix.mean(axis=0)
    matrix /= np.maximum(np.linalg.norm(matrix, axis=1, keepdims=True), 1e-12)
    seed_rows = [row for row, track_id in enumerate(ids) if catalog.tracks[track_id].album_id == album_id]
    if not seed_rows:
        return {}
    centroid = matrix[seed_rows].mean(axis=0)
    centroid /= max(float(np.linalg.norm(centroid)), 1e-12)
    return dict(zip(ids, (matrix @ centroid).tolist(), strict=True))
