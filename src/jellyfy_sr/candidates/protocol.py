"""Candidate generator interface."""

from __future__ import annotations

from typing import Protocol

from jellyfy_sr.candidates.catalog import CatalogSnapshot
from jellyfy_sr.domain.candidate import Candidate, RecommendationContext


class CandidateGenerator(Protocol):
    name: str

    def generate(
        self,
        context: RecommendationContext,
        limit: int,
        catalog: CatalogSnapshot,
    ) -> list[Candidate]: ...
