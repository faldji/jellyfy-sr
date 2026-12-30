"""Application configuration: YAML defaults, environment secrets."""

from __future__ import annotations

import re
from functools import lru_cache
from os import environ
from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import BaseModel, Field, field_validator
from pydantic_settings import (
    BaseSettings,
    PydanticBaseSettingsSource,
    SettingsConfigDict,
    YamlConfigSettingsSource,
)


class ServerSettings(BaseModel):
    host: str = "0.0.0.0"
    port: int = 8000


class DatabaseSettings(BaseModel):
    url: str = "postgresql+psycopg://jellyfy:jellyfy@127.0.0.1:5432/jellyfy_sr"


class JellyfinSettings(BaseModel):
    base_url: str = "http://jellyfin:8096"
    api_token: str = ""


class MediaSettings(BaseModel):
    paths: list[str] = Field(default_factory=lambda: ["/media/music"])


class AdminSettings(BaseModel):
    token: str = ""


BASELINE_WEIGHTS: dict[str, float] = {
    "taste": 0.25,
    "session": 0.20,
    "artist": 0.17,
    "audio": 0.18,
    "metadata": 0.05,
    "familiarity": 0.05,
    "novelty": 0.05,
    "agreement": 0.05,
}

# Small post-rank boosts per surface so they cannot drown relevance.
SURFACE_WEIGHTS: dict[str, dict[str, float]] = {
    "HOME": {"longTermTasteSimilarity": 0.08, "recentTasteSimilarity": 0.04, "fromPersonal": 0.04},
    "NEXT": {
        "sessionSimilarity": 0.16,
        "previousTrackSimilarity": 0.08,
        "audioSimilarity": 0.08,
        "artistContinuity": 0.05,
    },
    "SEARCH": {"queryMatchSimilarity": 0.22},
    "TRACK_RADIO": {"audioSimilarity": 0.26, "artistSimilarity": 0.10, "sessionSimilarity": 0.02},
    "ARTIST_RADIO": {"artistSimilarity": 0.28, "audioSimilarity": 0.12, "albumSimilarity": 0.04},
    "ALBUM_RADIO": {
        "albumSimilarity": 0.22,
        "artistSimilarity": 0.10,
        "audioSimilarity": 0.12,
        "sessionSimilarity": 0.02,
    },
}


class RecommendationSettings(BaseModel):
    default_limit: int = 20
    candidate_target: int = 800
    hybrid_lambda: float = Field(default=0.70, ge=0, le=1)
    recent_exposure_penalty: float = Field(default=0.03, ge=0, le=1)
    # Score taken off recently shown tracks (not for search); 0 disables.
    fatigue_penalty: float = Field(default=0.12, ge=0, le=1)
    fatigue_half_life_hours: float = Field(default=6.0, gt=0)
    baseline_weights: dict[str, float] = Field(default_factory=lambda: dict(BASELINE_WEIGHTS))
    surface_weights: dict[str, dict[str, float]] = Field(
        default_factory=lambda: {name: dict(weights) for name, weights in SURFACE_WEIGHTS.items()}
    )
    exploration_rate: dict[str, float] = Field(
        default_factory=lambda: {
            "HOME": 0.10,
            "NEXT": 0.10,
            # A radio stays on its seed, so it gets no exploration slots.
            "TRACK_RADIO": 0.0,
            "ARTIST_RADIO": 0.0,
            "ALBUM_RADIO": 0.0,
        }
    )

    # Partial overrides (YAML or the admin playground) keep the other defaults.
    @field_validator("baseline_weights")
    @classmethod
    def merge_baseline(cls, value: dict[str, float]) -> dict[str, float]:
        unknown = set(value) - set(BASELINE_WEIGHTS)
        if unknown or any(not 0 <= weight <= 1 for weight in value.values()):
            raise ValueError("baseline_weights must use known names with values in [0, 1]")
        return {**BASELINE_WEIGHTS, **value}

    @field_validator("surface_weights")
    @classmethod
    def merge_surfaces(cls, value: dict[str, dict[str, float]]) -> dict[str, dict[str, float]]:
        merged = {name: dict(weights) for name, weights in SURFACE_WEIGHTS.items()}
        for surface, weights in value.items():
            if surface not in merged or set(weights) - set(merged[surface]):
                raise ValueError("surface_weights must use known surfaces and signals")
            if any(not 0 <= weight <= 1 for weight in weights.values()):
                raise ValueError("surface_weights values must be in [0, 1]")
            merged[surface].update(weights)
        return merged


class EmbeddingSettings(BaseModel):
    interval_minutes: int = Field(default=15, gt=0)
    recent_window: int | None = Field(default=50, gt=0)
    long_taste_half_life_days: float = Field(default=180.0, gt=0)
    recent_taste_half_life_days: float = Field(default=14.0, gt=0)
    audio_model: str = "laion/clap-htsat-fused"
    audio_revision: str = "365dea6ef167def6676140ed93bbc43f84dabb28"
    # Longer clips make CLAP crop at random, so vectors would differ between runs.
    audio_seconds: int = Field(default=10, gt=0, le=10)
    audio_windows: int = Field(default=5, gt=0)
    audio_aggregation: Literal["max", "weighted_average", "recency_weighted", "user_profile"] = "max"
    audio_recency_half_life_days: float = Field(default=30.0, gt=0, allow_inf_nan=False)
    audio_missing_timestamp_policy: Literal["recent", "neutral", "oldest"] = "recent"

    @field_validator("audio_revision")
    @classmethod
    def require_pinned_revision(cls, value: str) -> str:
        if not re.fullmatch(r"[0-9a-f]{40}", value):
            raise ValueError("audio_revision must be a full 40-character commit SHA")
        return value


class TrainingSettings(BaseModel):
    schedule: str = "daily"
    minimum_new_events: int = 500
    train_fraction: float = 0.70
    validation_fraction: float = 0.15
    test_fraction: float = 0.15
    models_dir: str = "models"
    oof_folds: int = 5
    random_seed: int = 42
    auto_promote: bool = False
    minimum_relevant_listens: int = 20
    minimum_behavioral_items: int = Field(default=100, ge=1)
    max_skip_rate_increase: float = Field(default=0.05, ge=0, le=1, allow_inf_nan=False)
    max_completion_rate_decrease: float = Field(default=0.05, ge=0, le=1, allow_inf_nan=False)
    # Jellyfin user ids of test accounts whose listening is never trained on.
    excluded_users: list[str] = Field(default_factory=list)


class SessionSettings(BaseModel):
    inactivity_minutes: int = 30


class SyncSettings(BaseModel):
    interval_minutes: int = 5
    page_size: int = 200


class EnrichmentSettings(BaseModel):
    # Email or URL MusicBrainz requires. Empty disables the scheduled job.
    contact: str = ""
    retry_empty_days: int = Field(default=90, ge=1)


class OutcomeSettings(BaseModel):
    later_replay_days: int = 7
    favorite_window_days: int = 30
    training_ready_hours: int = 24
    interval_minutes: int = 5


def _default_config_path() -> Path:
    return Path("config/default.yaml")


def load_yaml_config(path: Path | None = None) -> dict[str, Any]:
    config_path = path
    if config_path is None:
        raw = environ.get("JELLYFY_CONFIG")
        config_path = Path(raw) if raw else _default_config_path()
    if not config_path.is_file():
        return {}
    loaded = yaml.safe_load(config_path.read_text())
    return loaded if isinstance(loaded, dict) else {}


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_prefix="JELLYFY_",
        env_nested_delimiter="__",
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
        yaml_file=environ.get("JELLYFY_CONFIG", "config/default.yaml"),
    )

    server: ServerSettings = Field(default_factory=ServerSettings)
    database: DatabaseSettings = Field(default_factory=DatabaseSettings)
    jellyfin: JellyfinSettings = Field(default_factory=JellyfinSettings)
    media: MediaSettings = Field(default_factory=MediaSettings)
    recommendation: RecommendationSettings = Field(default_factory=RecommendationSettings)
    training: TrainingSettings = Field(default_factory=TrainingSettings)
    embeddings: EmbeddingSettings = Field(default_factory=EmbeddingSettings)
    session: SessionSettings = Field(default_factory=SessionSettings)
    sync: SyncSettings = Field(default_factory=SyncSettings)
    enrichment: EnrichmentSettings = Field(default_factory=EnrichmentSettings)
    outcomes: OutcomeSettings = Field(default_factory=OutcomeSettings)
    admin: AdminSettings = Field(default_factory=AdminSettings)

    @classmethod
    def settings_customise_sources(
        cls,
        settings_cls: type[BaseSettings],
        init_settings: PydanticBaseSettingsSource,
        env_settings: PydanticBaseSettingsSource,
        dotenv_settings: PydanticBaseSettingsSource,
        file_secret_settings: PydanticBaseSettingsSource,
    ) -> tuple[PydanticBaseSettingsSource, ...]:
        yaml_path = environ.get("JELLYFY_CONFIG", "config/default.yaml")
        return (
            init_settings,
            env_settings,
            dotenv_settings,
            YamlConfigSettingsSource(settings_cls, yaml_file=yaml_path),
            file_secret_settings,
        )

    @classmethod
    def from_sources(cls, yaml_path: Path | None = None) -> Settings:
        if yaml_path is not None:
            environ["JELLYFY_CONFIG"] = str(yaml_path)
        return cls()


@lru_cache
def get_settings() -> Settings:
    return Settings.from_sources()


def reset_settings_cache() -> None:
    get_settings.cache_clear()
