"""Outcome recompute job."""

from __future__ import annotations

import logging

from jellyfy_sr.config import Settings, get_settings
from jellyfy_sr.behavior.outcomes import recompute_outcomes
from jellyfy_sr.db.session import session_scope

log = logging.getLogger(__name__)


def run_outcomes(settings: Settings | None = None, *, full: bool = False) -> int:
    settings = settings or get_settings()
    with session_scope() as session:
        updated = recompute_outcomes(session, settings, full=full)
    log.info("Recomputed %s recommendation outcomes", updated)
    return updated
