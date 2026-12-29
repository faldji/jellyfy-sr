from __future__ import annotations

from datetime import datetime, timezone
from uuid import uuid4

from jellyfy_sr.candidates.artist import ArtistSimilarityGenerator
from jellyfy_sr.candidates.catalog import ArtistView, CatalogSnapshot, TrackView, UserTrackView
from jellyfy_sr.candidates.engine import CandidateEngine, DEFAULT_GENERATORS
from jellyfy_sr.candidates.exploration import ExplorationGenerator
from jellyfy_sr.candidates.filter import filter_candidates
from jellyfy_sr.candidates.merge import merge_candidates
from jellyfy_sr.candidates.metadata import MetadataGenerator
from jellyfy_sr.candidates.personal import PersonalGenerator
from jellyfy_sr.domain.candidate import (
    ARTIST_SIMILARITY,
    EXPLORATION,
    METADATA,
    PERSONAL,
    Candidate,
    RecommendationContext,
    attach_ranks,
    scored,
)
from jellyfy_sr.domain.recommendation import RecommendationType


def _track(title: str, *, artist_id=None, genres=(), album_id=None) -> TrackView:
    return TrackView(
        id=uuid4(),
        artist_id=artist_id,
        album_id=album_id,
        title=title,
        year=2000,
        genres=tuple(genres),
        tags=(),
        duration_ms=180000,
    )


def _context(surface=RecommendationType.HOME, **kwargs) -> RecommendationContext:
    return RecommendationContext(
        user_id=kwargs.pop("user_id", uuid4()),
        server_id=kwargs.pop("server_id", uuid4()),
        surface=surface,
        **kwargs,
    )


def test_all_default_generators_exist_and_are_named() -> None:
    names = [generator.name for generator in DEFAULT_GENERATORS]
    assert names == [
        "personal",
        "artist_similarity",
        "metadata",
        "audio_similarity",
        "taste",
        "session",
        "exploration",
    ]


def test_merge_keeps_every_source() -> None:
    track_id = uuid4()
    left = scored(track_id, PERSONAL, 0.9)
    left.source_ranks[PERSONAL] = 1
    right = scored(track_id, METADATA, 0.4)
    right.source_ranks[METADATA] = 3
    merged = merge_candidates([left], [right])
    assert len(merged) == 1
    assert merged[0].sources == {PERSONAL, METADATA}
    assert merged[0].source_scores[PERSONAL] == 0.9
    assert merged[0].source_scores[METADATA] == 0.4
    assert merged[0].source_ranks[METADATA] == 3


def test_rank_percentile_is_one_for_first() -> None:
    items = [scored(uuid4(), PERSONAL, score) for score in (0.2, 0.9, 0.5)]
    ranked = attach_ranks(items, PERSONAL)
    assert ranked[0].source_percentiles[PERSONAL] == 1.0
    assert ranked[-1].source_percentiles[PERSONAL] == 0.0


def test_equal_generator_scores_have_deterministic_order() -> None:
    track_ids = sorted((uuid4(), uuid4(), uuid4()), key=str)
    items = [scored(track_id, PERSONAL, 1.0) for track_id in reversed(track_ids)]

    ranked = attach_ranks(items, PERSONAL)

    assert [item.track_id for item in ranked] == track_ids


def test_filter_drops_unavailable_and_current_track() -> None:
    current = _track("now")
    other = _track("next")
    gone = uuid4()
    catalog = CatalogSnapshot(tracks={current.id: current, other.id: other}, artists={}, user_tracks={}, user_artists={}, all_user_tracks={})
    context = _context(RecommendationType.NEXT, current_track_id=current.id)
    kept = filter_candidates(
        [scored(current.id, PERSONAL, 1), scored(other.id, PERSONAL, 1), scored(gone, PERSONAL, 1)],
        context,
        catalog,
    )
    assert [item.track_id for item in kept] == [other.id]


def test_personal_includes_favorites() -> None:
    fav = _track("fav")
    other = _track("other")
    user_id = uuid4()
    catalog = CatalogSnapshot(
        tracks={fav.id: fav, other.id: other},
        artists={},
        user_tracks={
            fav.id: UserTrackView(user_id, fav.id, True, 2, datetime.now(timezone.utc), 10000),
        },
        user_artists={},
        all_user_tracks={},
    )
    out = PersonalGenerator().generate(_context(user_id=user_id), 10, catalog)
    assert any(item.track_id == fav.id for item in out)
    assert all(PERSONAL in item.sources for item in out)


def test_metadata_search_matches_title() -> None:
    hit = _track("Paranoid Android")
    miss = _track("Yellow Submarine")
    catalog = CatalogSnapshot(tracks={hit.id: hit, miss.id: miss}, artists={}, user_tracks={}, user_artists={}, all_user_tracks={})
    out = MetadataGenerator().generate(_context(RecommendationType.SEARCH, query="paranoid"), 10, catalog)
    assert out[0].track_id == hit.id
    assert METADATA in out[0].sources


def test_artist_similarity_uses_genres_then_tracks() -> None:
    a1 = uuid4()
    a2 = uuid4()
    seed = _track("seed", artist_id=a1, genres=("rock",))
    neighbor = _track("neigh", artist_id=a2, genres=("rock",))
    catalog = CatalogSnapshot(
        tracks={seed.id: seed, neighbor.id: neighbor},
        artists={
            a1: ArtistView(a1, "Radiohead", ("rock",), ()),
            a2: ArtistView(a2, "Muse", ("rock",), ()),
        },
        user_tracks={},
        user_artists={},
        all_user_tracks={},
    )
    out = ArtistSimilarityGenerator().generate(
        _context(RecommendationType.ARTIST_RADIO, seed_track_id=seed.id), 10, catalog
    )
    assert any(item.track_id == neighbor.id and ARTIST_SIMILARITY in item.sources for item in out)


def test_exploration_is_not_uniform_random() -> None:
    known = _track("known", genres=("jazz",))
    novel = _track("novel", genres=("jazz",))
    other = _track("other", genres=("metal",))
    user = uuid4()
    catalog = CatalogSnapshot(
        tracks={known.id: known, novel.id: novel, other.id: other},
        artists={},
        user_tracks={known.id: UserTrackView(user, known.id, False, 20, None, 100000)},
        user_artists={},
        all_user_tracks={user: {known.id: UserTrackView(user, known.id, False, 20, None, 100000)}},
    )
    out = ExplorationGenerator().generate(_context(user_id=user), 10, catalog)
    assert all(EXPLORATION in item.sources for item in out)
    scores = {item.track_id: item.source_scores[EXPLORATION] for item in out}
    assert scores[novel.id] > scores[known.id]


def test_engine_preserves_provenance_after_dedupe() -> None:
    shared = _track("shared", genres=("pop",))
    fav_only = _track("fav")
    user = uuid4()
    catalog = CatalogSnapshot(
        tracks={shared.id: shared, fav_only.id: fav_only},
        artists={},
        user_tracks={
            shared.id: UserTrackView(user, shared.id, True, 3, datetime.now(timezone.utc), 20000),
            fav_only.id: UserTrackView(user, fav_only.id, True, 1, datetime.now(timezone.utc), 5000),
        },
        user_artists={},
        all_user_tracks={
            user: {
                shared.id: UserTrackView(user, shared.id, True, 3, None, 20000),
            },
            uuid4(): {
                shared.id: UserTrackView(uuid4(), shared.id, True, 2, None, 10000),
            },
        },
    )
    context = _context(RecommendationType.HOME, user_id=user, current_track_id=uuid4())
    results = CandidateEngine().generate(context, catalog)
    hit = next(item for item in results if item.track_id == shared.id)
    assert PERSONAL in hit.sources
    assert len(hit.sources) >= 1
    assert all(isinstance(item, Candidate) and item.sources for item in results)
