"""One vector per (entity, kind), tagged with the model that produced it."""

from __future__ import annotations

import math
import uuid
from collections.abc import Sequence

from sqlalchemy import select
from sqlalchemy.dialects.postgresql import insert
from sqlalchemy.orm import Session

from jellyfy_sr.db.models import TrackEmbedding, UserEmbedding
from jellyfy_sr.db.repositories import utcnow
from jellyfy_sr.embeddings.vector import to_tuple

AUDIO = "audio"
METADATA = "metadata"
LONG_TERM_TASTE = "long_term_taste"
RECENT_TASTE = "recent_taste"


def finite_vector(values: Sequence[float] | None, dimensions: int | None = None) -> tuple[float, ...] | None:
    if values is None:
        return None
    vector = to_tuple(values)
    if not vector or not all(map(math.isfinite, vector)):
        return None
    if dimensions is not None and len(vector) != dimensions:
        return None
    return vector


def _upsert(session: Session, model, key: dict, vector: Sequence[float], **values):
    stored = finite_vector(vector)
    if stored is None:
        raise ValueError("embedding vectors must be non-empty and contain only finite values")
    values.update(dimensions=len(stored), embedding=list(stored), created_at=utcnow())
    stmt = (
        insert(model)
        .values(**key, **values)
        .on_conflict_do_update(index_elements=list(key), set_=values)
        .returning(model)
    )
    return session.scalars(stmt.execution_options(populate_existing=True)).one()


def upsert_track_embedding(
    session: Session,
    *,
    track_id: uuid.UUID,
    kind: str,
    model_name: str,
    model_version: str,
    vector: Sequence[float],
    source_hash: str,
) -> TrackEmbedding:
    return _upsert(
        session,
        TrackEmbedding,
        {"track_id": track_id, "kind": kind},
        vector,
        model_name=model_name,
        model_version=model_version,
        source_hash=source_hash,
    )


def upsert_user_embedding(
    session: Session,
    *,
    user_id: uuid.UUID,
    kind: str,
    model_name: str,
    model_version: str,
    vector: Sequence[float],
) -> UserEmbedding:
    return _upsert(
        session,
        UserEmbedding,
        {"user_id": user_id, "kind": kind},
        vector,
        model_name=model_name,
        model_version=model_version,
    )


def track_embeddings(
    session: Session,
    *,
    kind: str,
    model_name: str,
    model_version: str,
    source_hashes: dict[uuid.UUID, str | None],
    dimensions: int,
) -> dict[uuid.UUID, tuple[float, ...]]:
    """Vectors from this model that still match their track's source (file or metadata)."""
    # Columns only: building thousands of ORM objects per request is measurable.
    rows = session.execute(
        select(TrackEmbedding.track_id, TrackEmbedding.source_hash, TrackEmbedding.embedding).where(
            TrackEmbedding.kind == kind,
            TrackEmbedding.model_name == model_name,
            TrackEmbedding.model_version == model_version,
            TrackEmbedding.track_id.in_(source_hashes),
        )
    )
    out: dict[uuid.UUID, tuple[float, ...]] = {}
    for track_id, source_hash, embedding in rows:
        expected = source_hashes.get(track_id)
        vector = finite_vector(embedding, dimensions)
        if expected and source_hash == expected and vector is not None:
            out[track_id] = vector
    return out


def user_embedding(
    session: Session,
    user_id: uuid.UUID,
    *,
    kind: str,
    model_name: str,
    model_version: str,
    dimensions: int,
) -> tuple[float, ...] | None:
    row = session.get(UserEmbedding, (user_id, kind))
    if row is None or row.model_name != model_name or row.model_version != model_version:
        return None
    return finite_vector(row.embedding, dimensions)
