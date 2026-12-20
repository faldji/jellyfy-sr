"""Application configuration: YAML defaults, environment secrets."""

from __future__ import annotations

from functools import lru_cache
from os import environ
from pathlib import Path
from typing import Any

import yaml
from pydantic import BaseModel, Field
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


class RecommendationSettings(BaseModel):
    default_limit: int = 20
    candidate_target: int = 800
    hybrid_lambda: float = 0.70
    recent_exposure_penalty: float = 0.03
    exploration_rate: dict[str, float] = Field(
        default_factory=lambda: {
            "HOME": 0.10,
            "NEXT": 0.10,
            "TRACK_RADIO": 0.10,
            "ARTIST_RADIO": 0.10,
            "ALBUM_RADIO": 0.10,
            "DISCOVER": 0.20,
        }
    )


class EmbeddingSettings(BaseModel):
    interval_minutes: int = 15
    recent_window: int = 50
    audio_seconds: int = 30
    sample_rate: int = 22050
    audio_batch_size: int = 40
    audio_model: str = "jellyfy-audio"
    audio_version: str = "v1"
    audio_dims: int = 64
    metadata_model: str = "jellyfy-metadata"
    metadata_version: str = "v1"
    metadata_dims: int = 64
    collaborative_model: str = "jellyfy-cf"
    collaborative_version: str = "v1"
    collaborative_dims: int = 32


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


class SessionSettings(BaseModel):
    inactivity_minutes: int = 30


class SyncSettings(BaseModel):
    interval_minutes: int = 5
    page_size: int = 200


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
        from os import environ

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
