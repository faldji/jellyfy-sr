from __future__ import annotations

from jellyfy_sr.db.models import (
    Album,
    Artist,
    ListeningEvent,
    RecommendationCandidate,
    RecommendationImpression,
    RecommendationOutcome,
    RecommendationRequest,
    RuntimeSetting,
    Track,
    TrackEmbedding,
    User,
    UserEmbedding,
)


def _fk(column, target_fullname: str):
    matches = [fk for fk in column.foreign_keys if fk.target_fullname == target_fullname]
    assert matches, f"no FK from {column} to {target_fullname}"
    return matches[0]


def test_library_entities_use_uuid_primary_keys() -> None:
    for model in (User, Artist, Album, Track):
        pk = list(model.__table__.primary_key.columns)
        assert len(pk) == 1
        assert str(pk[0].type) in {"UUID", "UUID()"} or pk[0].type.python_type.__name__ == "UUID"


def test_jellyfin_ids_are_not_primary_keys() -> None:
    assert "jellyfin_id" not in {c.name for c in Track.__table__.primary_key.columns}
    assert "jellyfin_user_id" not in {c.name for c in User.__table__.primary_key.columns}


def test_library_rows_have_tombstone_columns() -> None:
    for model in (User, Artist, Album, Track):
        assert "available" in model.__table__.c
        assert "retired_at" in model.__table__.c


def test_history_foreign_keys_restrict_library_deletes() -> None:
    assert _fk(ListeningEvent.__table__.c.track_id, "library.tracks.id").ondelete == "RESTRICT"
    assert _fk(ListeningEvent.__table__.c.user_id, "library.users.id").ondelete == "RESTRICT"
    assert (
        _fk(RecommendationImpression.__table__.c.track_id, "library.tracks.id").ondelete
        == "RESTRICT"
    )
    assert (
        _fk(RecommendationRequest.__table__.c.user_id, "library.users.id").ondelete == "RESTRICT"
    )


def test_request_records_bundle_and_schema_versions() -> None:
    columns = RecommendationRequest.__table__.c
    assert "model_version" in columns
    assert "feature_schema_version" in columns
    assert "candidate_schema_version" in columns


def test_candidate_pool_records_request_scope_and_expiry() -> None:
    request_columns = RecommendationRequest.__table__.c
    assert request_columns.candidate_pool_recorded_at.nullable
    model = RecommendationCandidate
    assert _fk(
        model.__table__.c.recommendation_request_id,
        "behavior.recommendation_requests.id",
    ).ondelete == "CASCADE"
    assert _fk(model.__table__.c.track_id, "library.tracks.id").ondelete == "CASCADE"
    assert "recommendation_candidates_created_at_idx" in {
        index.name for index in model.__table__.indexes
    }


def test_listening_events_are_idempotent_on_source_and_event_id() -> None:
    names = {constraint.name for constraint in ListeningEvent.__table__.constraints}
    assert "listening_events_source_event_key" in names


def test_outcome_status_defaults_to_observing() -> None:
    column = RecommendationOutcome.__table__.c.outcome_status
    assert column.server_default is not None
    assert "OBSERVING" in str(column.server_default.arg)


def test_track_media_path_and_hash_are_server_side_columns() -> None:
    assert "media_path" in Track.__table__.c
    assert "media_hash" in Track.__table__.c


def test_embeddings_keep_one_row_per_entity_and_kind() -> None:
    assert [column.name for column in TrackEmbedding.__table__.primary_key] == ["track_id", "kind"]
    assert [column.name for column in UserEmbedding.__table__.primary_key] == ["user_id", "kind"]
    assert "source_hash" in TrackEmbedding.__table__.c
    assert RuntimeSetting.__table__.schema == "features"
    assert {"key", "value", "updated_at"} <= set(RuntimeSetting.__table__.c.keys())
