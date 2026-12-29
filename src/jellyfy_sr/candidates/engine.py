"""Run independent generators, then merge, normalize, and filter."""

from __future__ import annotations

from jellyfy_sr.candidates.artist import ArtistSimilarityGenerator
from jellyfy_sr.candidates.audio import AudioSimilarityGenerator
from jellyfy_sr.candidates.catalog import CatalogSnapshot, load_catalog
from jellyfy_sr.candidates.exploration import ExplorationGenerator
from jellyfy_sr.candidates.filter import filter_candidates
from jellyfy_sr.candidates.merge import merge_candidates, normalize_merged
from jellyfy_sr.candidates.metadata import MetadataGenerator
from jellyfy_sr.candidates.personal import PersonalGenerator
from jellyfy_sr.candidates.protocol import CandidateGenerator
from jellyfy_sr.candidates.quotas import quotas_for
from jellyfy_sr.candidates.session import SessionGenerator
from jellyfy_sr.candidates.taste import TasteGenerator
from jellyfy_sr.config import EmbeddingSettings
from jellyfy_sr.domain.candidate import Candidate, RecommendationContext
from sqlalchemy.orm import Session

DEFAULT_GENERATORS: tuple[CandidateGenerator, ...] = (
    PersonalGenerator(),
    ArtistSimilarityGenerator(),
    MetadataGenerator(),
    AudioSimilarityGenerator(),
    TasteGenerator(),
    SessionGenerator(),
    ExplorationGenerator(),
)


class CandidateEngine:
    def __init__(self, generators: tuple[CandidateGenerator, ...] | None = None) -> None:
        self.generators = generators or DEFAULT_GENERATORS

    def generate(
        self,
        context: RecommendationContext,
        catalog: CatalogSnapshot,
        *,
        target: int | None = None,
    ) -> list[Candidate]:
        quotas = quotas_for(context.surface)
        batches: list[list[Candidate]] = []
        for generator in self.generators:
            limit = quotas.get(generator.name, 0)
            if limit <= 0:
                continue
            batches.append(generator.generate(context, limit, catalog))
        merged = merge_candidates(*batches)
        filtered = filter_candidates(merged, context, catalog)
        normalized = normalize_merged(filtered)
        if target is not None:
            return _prefer(normalized)[:target]
        return _prefer(normalized)

    def generate_from_session(
        self,
        session: Session,
        context: RecommendationContext,
        *,
        embedding_settings: EmbeddingSettings | None = None,
    ) -> list[Candidate]:
        catalog = load_catalog(
            session,
            server_id=context.server_id,
            user_id=context.user_id,
            session_id=context.session_id,
            embedding_settings=embedding_settings,
        )
        return self.generate(context, catalog)


def _prefer(candidates: list[Candidate]) -> list[Candidate]:
    def key(candidate: Candidate) -> tuple[int, float]:
        best = max(candidate.source_percentiles.values(), default=0.0)
        return (len(candidate.sources), best)

    return sorted(candidates, key=key, reverse=True)
