"""Recommendation pipeline: candidates → hybrid/baseline → policy → persist."""

from __future__ import annotations

import logging
import uuid
from dataclasses import dataclass
from datetime import datetime, timedelta
from typing import Any

from sqlalchemy import select
from sqlalchemy.orm import Session

from jellyfy_sr.behavior.recommendations import (
    CandidatePoolDraft,
    ImpressionDraft,
    persist_recommendation,
)
from jellyfy_sr.behavior.sessions import resolve_session
from jellyfy_sr.candidates.catalog import load_catalog
from jellyfy_sr.candidates.engine import CandidateEngine
from jellyfy_sr.candidates.metadata import SIGNAL_FEATURES
from jellyfy_sr.config import Settings
from jellyfy_sr.db.behavior import BehaviorRepository
from jellyfy_sr.db.models import (
    ListeningEvent,
    RecommendationImpression,
    RecommendationRequest,
    Track,
    User,
)
from jellyfy_sr.db.repositories import LibraryRepository, utcnow
from jellyfy_sr.domain.candidate import RecommendationContext
from jellyfy_sr.domain.recommendation import (
    BASELINE_MODEL_VERSION,
    CANDIDATE_SCHEMA_VERSION,
    DEFAULT_MODEL_NAME,
    FEATURE_SCHEMA_VERSION,
    RecommendationType,
)
from jellyfy_sr.features.builder import FeatureBuilder
from jellyfy_sr.models.baseline import baseline_score
from jellyfy_sr.models.hybrid import get_scorer, hybrid_score
from jellyfy_sr.policy.album_radio import apply_album_radio
from jellyfy_sr.policy.language_fit import apply_seed_language
from jellyfy_sr.policy.coldstart import apply_cold_start
from jellyfy_sr.policy.diversity import ScoredCandidate, apply_diversity
from jellyfy_sr.policy.exploration import apply_exploration
from jellyfy_sr.policy.explanation import explain
from jellyfy_sr.policy.fatigue import apply_fatigue
from jellyfy_sr.policy.surface import apply_surface

log = logging.getLogger(__name__)


@dataclass
class PublicRecommendation:
    track_id: str
    score: float
    reason: dict[str, Any]


@dataclass
class RecommendationResult:
    request_id: uuid.UUID | None
    model_version: str
    recommendations: list[PublicRecommendation]
    debug: list[dict[str, Any]]


class RecommendService:
    def __init__(self, session: Session, settings: Settings) -> None:
        self.session = session
        self.settings = settings
        self.library = LibraryRepository(session)
        self.behavior = BehaviorRepository(session)
        self.engine = CandidateEngine()

    def recommend(
        self,
        user: User,
        surface: RecommendationType,
        *,
        limit: int | None = None,
        query: str | None = None,
        client_session_id: str | None = None,
        current_track_jellyfin_id: str | None = None,
        seed_track_jellyfin_id: str | None = None,
        seed_artist_jellyfin_id: str | None = None,
        seed_album_jellyfin_id: str | None = None,
        as_of: datetime | None = None,
        record: bool = True,
    ) -> RecommendationResult:
        """``record=False`` previews: nothing is persisted, so it never counts as history."""
        now = as_of or utcnow()
        limit = limit or self.settings.recommendation.default_limit
        limit = max(1, min(limit, 100))
        seed_track = self._track(user.server_id, seed_track_jellyfin_id)
        seed_artist = self.library.get_artist_by_jellyfin_id(user.server_id, seed_artist_jellyfin_id) if seed_artist_jellyfin_id else None
        seed_album = self.library.get_album_by_jellyfin_id(user.server_id, seed_album_jellyfin_id) if seed_album_jellyfin_id else None
        current = self._track(user.server_id, current_track_jellyfin_id)
        listening_session = None
        if client_session_id and record:
            listening_session = resolve_session(
                self.behavior,
                user,
                client_session_id=client_session_id,
                occurred_at=now,
                touch=True,
                inactivity_minutes=self.settings.session.inactivity_minutes,
            )
        context = RecommendationContext(
            user_id=user.id,
            server_id=user.server_id,
            surface=surface,
            seed_track_id=seed_track.id if seed_track else None,
            seed_artist_id=seed_artist.id if seed_artist else None,
            seed_album_id=seed_album.id if seed_album else None,
            session_id=listening_session.id if listening_session else None,
            current_track_id=current.id if current else None,
            limit=limit,
            query=query,
        )
        catalog = load_catalog(
            self.session,
            server_id=user.server_id,
            user_id=user.id,
            session_id=context.session_id,
            embedding_settings=self.settings.embeddings,
            as_of=now,
        )
        events = list(
            self.session.scalars(
                select(ListeningEvent).where(
                    ListeningEvent.user_id == user.id,
                    ListeningEvent.occurred_at <= now,
                )
            )
        )
        raw = self.engine.generate(context, catalog, target=self.settings.recommendation.candidate_target)
        builder = FeatureBuilder(catalog, events)
        scored, model_version = self._score(raw, builder, context, now)
        apply_surface(scored, surface, self.settings.recommendation.surface_weights)
        apply_cold_start(scored)
        if surface is not RecommendationType.SEARCH:
            self._apply_fatigue(scored, user.id, now)
        if surface is RecommendationType.ALBUM_RADIO and context.seed_album_id:
            scored = apply_album_radio(scored, context.seed_album_id, catalog)
        elif surface is RecommendationType.TRACK_RADIO and context.seed_track_id:
            scored = apply_seed_language(scored, catalog, seed_track_id=context.seed_track_id)
        elif surface is RecommendationType.ARTIST_RADIO and context.seed_artist_id:
            scored = apply_seed_language(scored, catalog, seed_artist_id=context.seed_artist_id)
        scored.sort(key=lambda item: item.relevance, reverse=True)
        diversified = apply_diversity(scored, catalog)
        rate = self.settings.recommendation.exploration_rate.get(surface.value, 0.10)
        finalists = apply_exploration(diversified, limit=limit, rate=rate)

        public: list[PublicRecommendation] = []
        drafts: list[ImpressionDraft] = []
        debug: list[dict[str, Any]] = []
        served_features: dict[str, Any] = {}
        for position, item in enumerate(finalists):
            track = self.session.get(Track, item.candidate.track_id)
            if track is None:
                continue
            # Training reuses these, so it sees exactly what serving scored.
            served_features[str(track.id)] = item.features.to_record()
            reason = explain(item.candidate, item.features)
            persisted_feature_scores = dict(item.candidate.feature_scores)
            for name in SIGNAL_FEATURES:
                if item.features.is_available(name):
                    persisted_feature_scores[name] = item.features.get(name)
            public.append(
                PublicRecommendation(track_id=track.jellyfin_id, score=round(item.final, 4), reason=reason)
            )
            drafts.append(
                ImpressionDraft(
                    track_id=track.id,
                    position=position,
                    score=item.final,
                    reason=reason,
                    candidate_sources=sorted(item.candidate.sources),
                    candidate_scores={
                        **item.candidate.source_scores,
                        **{
                            f"feature:{name}": score
                            for name, score in persisted_feature_scores.items()
                        },
                        **{
                            f"rank:{name}": float(rank)
                            for name, rank in item.candidate.source_ranks.items()
                        },
                        **{
                            f"percentile:{name}": score
                            for name, score in item.candidate.source_percentiles.items()
                        },
                    },
                )
            )
            artist = catalog.artists.get(track.artist_id) if track.artist_id else None
            debug.append(
                {
                    "trackId": track.jellyfin_id,
                    "title": track.title,
                    "artist": artist.name if artist else None,
                    "reason": reason,
                    "finalScore": round(item.final, 4),
                    "sources": sorted(item.candidate.sources),
                    "features": {
                        key: item.features.get(key)
                        for key in (
                            "artistSimilarity",
                            "audioSimilarity",
                            "longTermTasteSimilarity",
                            "sessionSimilarity",
                            "novelty",
                            "generatorAgreement",
                        )
                    },
                    "model": {
                        "version": model_version,
                        "baselineScore": None if item.baseline is None else round(item.baseline, 4),
                        "learnedRankScore": None if item.learned is None else round(item.learned, 4),
                        "hybridScore": round(item.relevance, 4),
                    },
                }
            )

        if not record:
            return RecommendationResult(
                request_id=None, model_version=model_version, recommendations=public, debug=debug
            )

        seed_type = None
        seed_id = None
        if seed_track:
            seed_type, seed_id = "track", seed_track.id
        elif seed_artist:
            seed_type, seed_id = "artist", seed_artist.id
        elif seed_album:
            seed_type, seed_id = "album", seed_album.id
        request = persist_recommendation(
            self.session,
            server_id=user.server_id,
            user_id=user.id,
            recommendation_type=surface,
            impressions=drafts,
            candidate_pool=[
                CandidatePoolDraft(
                    track_id=candidate.track_id,
                    candidate_sources=sorted(candidate.sources),
                )
                for candidate in raw
            ],
            session_id=context.session_id,
            seed_type=seed_type,
            seed_id=seed_id,
            model_name=DEFAULT_MODEL_NAME,
            model_version=model_version,
            feature_schema_version=FEATURE_SCHEMA_VERSION,
            candidate_schema_version=CANDIDATE_SCHEMA_VERSION,
            context={
                "debug": debug,
                "features": served_features,
                "query": context.query,
                "currentTrackId": (
                    str(context.current_track_id)
                    if context.current_track_id
                    else None
                ),
            },
            requested_at=now,
        )
        return RecommendationResult(
            request_id=request.id,
            model_version=model_version,
            recommendations=public,
            debug=debug,
        )

    def _score(
        self, raw, builder: FeatureBuilder, context: RecommendationContext, now: datetime
    ) -> tuple[list[ScoredCandidate], str]:
        scored: list[ScoredCandidate] = []
        penalty = self.settings.recommendation.recent_exposure_penalty
        for candidate in raw:
            features = builder.build(context, candidate, now)
            base = baseline_score(
                features,
                recent_exposure_penalty=penalty,
                weights=self.settings.recommendation.baseline_weights,
            )
            scored.append(
                ScoredCandidate(
                    candidate=candidate,
                    features=features,
                    relevance=base,
                    final=base,
                    baseline=base,
                    learned=None,
                )
            )
        if not scored:
            return scored, BASELINE_MODEL_VERSION
        scorer = get_scorer(self.settings, self.session)
        if scorer is None:
            return scored, BASELINE_MODEL_VERSION
        try:
            learned = scorer.learned_scores(
                [item.features for item in scored],
                baselines=[item.baseline or 0.0 for item in scored],
            )
        except Exception:
            log.exception("Active ML bundle failed; falling back to baseline")
            return scored, BASELINE_MODEL_VERSION
        blend = self.settings.recommendation.hybrid_lambda
        for item, rank_score in zip(scored, learned, strict=True):
            item.learned = rank_score
            item.relevance = hybrid_score(rank_score, item.baseline or 0.0, blend)
            item.final = item.relevance
        return scored, scorer.model_version

    def _apply_fatigue(self, scored: list[ScoredCandidate], user_id: uuid.UUID, now: datetime) -> None:
        config = self.settings.recommendation
        if not config.fatigue_penalty:
            return
        showings = self.session.execute(
            select(RecommendationImpression.track_id, RecommendationImpression.shown_at)
            .join(
                RecommendationRequest,
                RecommendationRequest.id == RecommendationImpression.recommendation_request_id,
            )
            .where(
                RecommendationRequest.user_id == user_id,
                RecommendationImpression.shown_at <= now,
                # Older showings have decayed to almost nothing.
                RecommendationImpression.shown_at > now - timedelta(hours=8 * config.fatigue_half_life_hours),
            )
        ).all()
        apply_fatigue(
            scored,
            showings,
            now=now,
            penalty=config.fatigue_penalty,
            half_life_hours=config.fatigue_half_life_hours,
        )

    def debug_payload(self, request_id: uuid.UUID) -> dict[str, Any] | None:
        request = self.session.get(RecommendationRequest, request_id)
        if request is None:
            return None
        return {
            "requestId": str(request.id),
            "modelVersion": request.model_version,
            "items": request.context.get("debug", []),
        }

    def _track(self, server_id: uuid.UUID, jellyfin_id: str | None) -> Track | None:
        if not jellyfin_id:
            return None
        return self.library.get_track_by_jellyfin_id(server_id, jellyfin_id)
