from jellyfy_sr.candidates.quotas import quotas_for
from jellyfy_sr.config import SURFACE_WEIGHTS, RecommendationSettings
from jellyfy_sr.domain.candidate import (
    ARTIST_SIMILARITY,
    AUDIO_SIMILARITY,
    EXPLORATION,
    PERSONAL,
    TASTE,
)
from jellyfy_sr.domain.recommendation import RecommendationType

RADIOS = (
    RecommendationType.TRACK_RADIO,
    RecommendationType.ARTIST_RADIO,
    RecommendationType.ALBUM_RADIO,
)


def test_radio_recall_is_dominated_by_seed_relatedness() -> None:
    for surface in RADIOS:
        quotas = quotas_for(surface)
        assert quotas[EXPLORATION] == 0
        assert quotas[PERSONAL] == 0
        assert quotas[TASTE] <= 10
        related = quotas[ARTIST_SIMILARITY] + quotas[AUDIO_SIMILARITY]
        assert related >= 0.6 * sum(quotas.values())


def test_radios_have_no_exploration_slots() -> None:
    rates = RecommendationSettings().exploration_rate
    assert all(rates[surface.value] == 0 for surface in RADIOS)


def test_radio_boosts_favour_seed_signals_over_session() -> None:
    for surface in RADIOS:
        weights = SURFACE_WEIGHTS[surface.value]
        assert weights.get("sessionSimilarity", 0) <= 0.02
        assert weights.get("artistSimilarity", 0) + weights.get("audioSimilarity", 0) >= 0.2


def test_other_surfaces_keep_their_budgets() -> None:
    assert quotas_for(RecommendationType.HOME)[EXPLORATION] == 25
    assert quotas_for(RecommendationType.NEXT)[EXPLORATION] == 25
    assert quotas_for(RecommendationType.SEARCH)[TASTE] == 100
    rates = RecommendationSettings().exploration_rate
    assert rates["HOME"] == 0.10 and rates["NEXT"] == 0.10
