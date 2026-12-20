"""Persist embeddings into features.* tables."""

from __future__ import annotations

import uuid
from collections.abc import Sequence

from sqlalchemy import select
from sqlalchemy.dialects.postgresql import insert
from sqlalchemy.orm import Session

from jellyfy_sr.db.models import ArtistEmbedding, TrackEmbedding, UserEmbedding
from jellyfy_sr.db.repositories import utcnow
from jellyfy_sr.embeddings.vector import to_tuple


def upsert_track_embedding(
    session: Session,
    *,
    track_id: uuid.UUID,
    embedding_type: str,
    model_name: str,
    model_version: str,
    vector: Sequence[float],
) -> TrackEmbedding:
    values = {
        "track_id": track_id,
        "embedding_type": embedding_type,
        "model_name": model_name,
        "model_version": model_version,
        "dimensions": len(vector),
        "embedding": list(to_tuple(vector)),
        "created_at": utcnow(),
    }
    stmt = (
        insert(TrackEmbedding)
        .values(**values)
        .on_conflict_do_update(
            constraint="track_embeddings_identity_key",
            set_={
                TrackEmbedding.dimensions: values["dimensions"],
                TrackEmbedding.embedding: values["embedding"],
                TrackEmbedding.created_at: values["created_at"],
            },
        )
        .returning(TrackEmbedding)
    )
    return session.scalars(stmt.execution_options(populate_existing=True)).one()


def upsert_artist_embedding(
    session: Session,
    *,
    artist_id: uuid.UUID,
    embedding_type: str,
    model_name: str,
    model_version: str,
    vector: Sequence[float],
) -> ArtistEmbedding:
    values = {
        "artist_id": artist_id,
        "embedding_type": embedding_type,
        "model_name": model_name,
        "model_version": model_version,
        "dimensions": len(vector),
        "embedding": list(to_tuple(vector)),
        "created_at": utcnow(),
    }
    stmt = (
        insert(ArtistEmbedding)
        .values(**values)
        .on_conflict_do_update(
            constraint="artist_embeddings_identity_key",
            set_={
                ArtistEmbedding.dimensions: values["dimensions"],
                ArtistEmbedding.embedding: values["embedding"],
                ArtistEmbedding.created_at: values["created_at"],
            },
        )
        .returning(ArtistEmbedding)
    )
    return session.scalars(stmt.execution_options(populate_existing=True)).one()


def upsert_user_embedding(
    session: Session,
    *,
    user_id: uuid.UUID,
    embedding_type: str,
    model_name: str,
    model_version: str,
    vector: Sequence[float],
) -> UserEmbedding:
    values = {
        "user_id": user_id,
        "embedding_type": embedding_type,
        "model_name": model_name,
        "model_version": model_version,
        "dimensions": len(vector),
        "embedding": list(to_tuple(vector)),
        "created_at": utcnow(),
    }
    stmt = (
        insert(UserEmbedding)
        .values(**values)
        .on_conflict_do_update(
            constraint="user_embeddings_identity_key",
            set_={
                UserEmbedding.dimensions: values["dimensions"],
                UserEmbedding.embedding: values["embedding"],
                UserEmbedding.created_at: values["created_at"],
            },
        )
        .returning(UserEmbedding)
    )
    return session.scalars(stmt.execution_options(populate_existing=True)).one()


def existing_track_embeddings(
    session: Session, *, embedding_type: str, model_name: str, model_version: str
) -> dict[uuid.UUID, TrackEmbedding]:
    rows = session.scalars(
        select(TrackEmbedding).where(
            TrackEmbedding.embedding_type == embedding_type,
            TrackEmbedding.model_name == model_name,
            TrackEmbedding.model_version == model_version,
        )
    )
    return {row.track_id: row for row in rows}
