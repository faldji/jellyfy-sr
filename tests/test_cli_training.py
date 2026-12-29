from __future__ import annotations

import pytest

from jellyfy_sr.cli import main
from jellyfy_sr.config import Settings, TrainingSettings
from jellyfy_sr.jobs.training import run_training_check


def test_cli_exposes_train_and_model_help() -> None:
    with pytest.raises(SystemExit) as exited:
        main(["train", "--help"])
    assert exited.value.code == 0
    with pytest.raises(SystemExit) as exited:
        main(["model", "promote", "--help"])
    assert exited.value.code == 0
    with pytest.raises(SystemExit) as exited:
        main(["dataset", "build", "--help"])
    assert exited.value.code == 0
    with pytest.raises(SystemExit) as exited:
        main(["embeddings", "--help"])
    assert exited.value.code == 0


def test_training_check_skips_below_threshold(monkeypatch) -> None:
    class _Scope:
        def __enter__(self):
            return object()

        def __exit__(self, *args):
            return False

    monkeypatch.setattr("jellyfy_sr.jobs.training.session_scope", lambda: _Scope())
    monkeypatch.setattr("jellyfy_sr.jobs.training.count_new_events", lambda _session: 12)
    settings = Settings(training=TrainingSettings(minimum_new_events=500))
    report = run_training_check(settings)
    assert report.status == "skipped"
    assert "12" in report.message
