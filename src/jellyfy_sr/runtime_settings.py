"""Ranking weights saved from the admin playground, layered over config."""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, ConfigDict
from sqlalchemy.orm import Session

from jellyfy_sr.config import RecommendationSettings, Settings
from jellyfy_sr.db.models import RuntimeSetting

RANKING_KEY = "ranking"


class RankingWeights(BaseModel):
    model_config = ConfigDict(extra="forbid")

    hybrid_lambda: float | None = None
    fatigue_penalty: float | None = None
    baseline_weights: dict[str, float] | None = None
    surface_weights: dict[str, dict[str, float]] | None = None
    exploration_rate: dict[str, float] | None = None


def apply_ranking(settings: Settings, weights: RankingWeights) -> Settings:
    """Validated copy of settings with the overrides applied."""
    current = settings.recommendation.model_dump()
    for name, value in weights.model_dump(exclude_none=True).items():
        if isinstance(value, dict):
            merged = dict(current[name])
            for key, item in value.items():
                merged[key] = {**merged.get(key, {}), **item} if isinstance(item, dict) else item
            current[name] = merged
        else:
            current[name] = value
    recommendation = RecommendationSettings.model_validate(current)
    return settings.model_copy(update={"recommendation": recommendation})


def ranking_values(settings: Settings) -> dict[str, Any]:
    return settings.recommendation.model_dump(include=set(RankingWeights.model_fields))


def settings_for_session(session: Session, base: Settings | None = None) -> Settings:
    settings = base or Settings.from_sources()
    row = session.get(RuntimeSetting, RANKING_KEY)
    if row is None:
        return settings
    return apply_ranking(settings, RankingWeights.model_validate(row.value))


def save_ranking(session: Session, weights: RankingWeights, base: Settings) -> Settings:
    updated = apply_ranking(base, weights)
    value = ranking_values(updated)
    row = session.get(RuntimeSetting, RANKING_KEY)
    if row is None:
        session.add(RuntimeSetting(key=RANKING_KEY, value=value))
    else:
        row.value = value
    session.flush()
    return updated


def clear_ranking(session: Session) -> None:
    row = session.get(RuntimeSetting, RANKING_KEY)
    if row is not None:
        session.delete(row)
        session.flush()
