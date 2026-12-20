"""Track and user collaborative embeddings from weighted implicit feedback."""

from __future__ import annotations

import math
import uuid

import numpy as np
from sklearn.decomposition import TruncatedSVD

from jellyfy_sr.embeddings.vector import l2_normalize, pad_or_trim

COLLABORATIVE_MODEL = "jellyfy-cf"
COLLABORATIVE_VERSION = "v1"
COLLABORATIVE_DIMS = 32


def interaction_weight(*, is_favorite: bool, play_count: int, total_play_ms: int) -> float:
    if is_favorite:
        base = 2.0
    elif play_count <= 0:
        return 0.0
    else:
        base = math.log1p(play_count)
    if total_play_ms and total_play_ms < 10_000:
        base *= 0.35
    return float(base)


def factorize(
    weights: dict[uuid.UUID, dict[uuid.UUID, float]],
    *,
    dims: int = COLLABORATIVE_DIMS,
    seed: int = 42,
) -> tuple[dict[uuid.UUID, np.ndarray], dict[uuid.UUID, np.ndarray]]:
    """Return (user_vectors, track_vectors) in a shared latent space."""
    users = [user_id for user_id, tracks in weights.items() if tracks]
    tracks = sorted({track_id for user_tracks in weights.values() for track_id in user_tracks})
    if len(users) < 2 or len(tracks) < 2:
        return {}, {}
    components = min(dims, len(users) - 1, len(tracks) - 1)
    if components < 1:
        return {}, {}
    matrix = np.zeros((len(users), len(tracks)), dtype=np.float64)
    track_index = {track_id: index for index, track_id in enumerate(tracks)}
    for row, user_id in enumerate(users):
        for track_id, weight in weights[user_id].items():
            matrix[row, track_index[track_id]] = weight
    solver = TruncatedSVD(n_components=components, random_state=seed)
    user_factors = solver.fit_transform(matrix)
    track_factors = solver.components_.T
    user_vectors = {user_id: l2_normalize(pad_or_trim(user_factors[row], dims)) for row, user_id in enumerate(users)}
    track_vectors = {
        track_id: l2_normalize(pad_or_trim(track_factors[index], dims)) for index, track_id in enumerate(tracks)
    }
    return user_vectors, track_vectors
