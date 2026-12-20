"""Recording/version grouping. Not audio similarity — title+artist+duration only."""

from __future__ import annotations

import re
import uuid

from jellyfy_sr.candidates.catalog import TrackView

_PAREN = re.compile(r"\([^)]*\)|\[[^\]]*\]")
_SPACE = re.compile(r"\s+")


def version_key(track: TrackView) -> tuple[uuid.UUID | None, str, int]:
    title = _PAREN.sub(" ", track.title.lower())
    title = _SPACE.sub(" ", title).strip()
    duration_bucket = (track.duration_ms or 0) // 5000
    return (track.artist_id, title, duration_bucket)
