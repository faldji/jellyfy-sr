"""Prune candidate-pool telemetry after its retention period."""

from __future__ import annotations

import logging

from jellyfy_sr.behavior.candidate_pool import purge_expired_candidate_pool
from jellyfy_sr.db.session import session_scope

log = logging.getLogger(__name__)


def run_candidate_pool_cleanup() -> int:
    with session_scope() as session:
        deleted = purge_expired_candidate_pool(session)
    if deleted:
        log.info("Removed %s expired recommendation candidate rows", deleted)
    return deleted
