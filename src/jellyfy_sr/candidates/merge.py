"""Merge, deduplicate, and normalize candidates."""

from __future__ import annotations

import uuid

from jellyfy_sr.domain.candidate import Candidate, attach_ranks


def merge_candidates(*batches: list[Candidate]) -> list[Candidate]:
    by_id: dict[uuid.UUID, Candidate] = {}
    for batch in batches:
        for candidate in batch:
            existing = by_id.get(candidate.track_id)
            by_id[candidate.track_id] = existing.merge(candidate) if existing else candidate
    return list(by_id.values())


def normalize_merged(candidates: list[Candidate]) -> list[Candidate]:
    sources: set[str] = set()
    for candidate in candidates:
        sources.update(candidate.sources)
    for source in sources:
        subset = [item for item in candidates if source in item.sources]
        attach_ranks(subset, source)
    return candidates
