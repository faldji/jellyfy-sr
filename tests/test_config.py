from __future__ import annotations

from pathlib import Path

from jellyfy_sr.config import Settings, load_yaml_config


def test_yaml_defaults_match_spec(tmp_path: Path) -> None:
    config_path = Path("config/default.yaml")
    data = load_yaml_config(config_path)
    assert data["recommendation"]["candidate_target"] == 800
    assert data["recommendation"]["hybrid_lambda"] == 0.70
    assert data["session"]["inactivity_minutes"] == 30
    assert data["training"]["minimum_new_events"] == 500
    assert data["training"]["minimum_relevant_listens"] == 20


def test_environment_overrides_database_url(monkeypatch) -> None:
    monkeypatch.setenv(
        "JELLYFY_DATABASE__URL",
        "postgresql+psycopg://override:secret@db:5432/jellyfy_sr",
    )
    settings = Settings.from_sources()
    assert settings.database.url.endswith("@db:5432/jellyfy_sr")
    assert "secret" in settings.database.url
