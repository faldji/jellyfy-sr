"""Evaluate a scored example list or an on-disk bundle."""

from __future__ import annotations

from typing import Sequence

from jellyfy_sr.config import Settings, get_settings
from jellyfy_sr.db.session import session_scope
from jellyfy_sr.models.bundle import load_bundle, models_root
from jellyfy_sr.models.hybrid import HybridScorer
from jellyfy_sr.training.dataset import TrainingExample, build_dataset
from jellyfy_sr.training.metrics import metrics_for_scored_examples
from jellyfy_sr.training.split import chronological_split


def evaluate_examples(examples: Sequence[TrainingExample], scores: Sequence[float]) -> dict[str, float]:
    if not examples:
        return {
            "ndcg_at_10": 0.0,
            "recall_at_10": 0.0,
            "recall_at_20": 0.0,
            "mrr": 0.0,
            "hit_rate_at_10": 0.0,
            "groups": 0.0,
        }
    return metrics_for_scored_examples(examples, scores)


def evaluate_bundle_on_examples(scorer: HybridScorer, examples: Sequence[TrainingExample], *, blend_lambda: float) -> dict[str, float]:
    if not examples:
        return evaluate_examples([], [])
    learned = scorer.learned_scores(
        [example.features for example in examples],
        baselines=[example.baseline_score for example in examples],
        positions=[float(example.position) for example in examples],
        exposures=[float(example.exposure_level) for example in examples],
        impression_known=True,
    )
    scores = [
        blend_lambda * learned[index] + (1.0 - blend_lambda) * example.baseline_score
        for index, example in enumerate(examples)
    ]
    return evaluate_examples(examples, scores)


def run_evaluate(settings: Settings | None = None, *, version: str | None = None) -> dict:
    settings = settings or get_settings()
    root = models_root(settings.training.models_dir)
    directory = root / "versions" / version if version else root / "active"
    if version is None and not (directory / "manifest.json").is_file():
        return {"status": "skipped", "message": "no active model bundle"}
    scorer = HybridScorer.try_load(directory)
    if scorer is None:
        # try_load already failed; load_bundle gives a clearer error for CLI
        if not (directory / "manifest.json").is_file():
            return {"status": "error", "message": f"bundle not found: {directory}"}
        try:
            load_bundle(directory)
        except Exception as exc:
            return {"status": "error", "message": str(exc)}
        return {"status": "error", "message": "bundle failed schema or artifact checks"}
    with session_scope() as session:
        examples = build_dataset(session, settings)
    split = chronological_split(
        examples,
        train_fraction=settings.training.train_fraction,
        validation_fraction=settings.training.validation_fraction,
        test_fraction=settings.training.test_fraction,
    )
    blend = settings.recommendation.hybrid_lambda
    payload = {
        "status": "ok",
        "modelVersion": scorer.model_version,
        "validation": evaluate_bundle_on_examples(scorer, split.validation, blend_lambda=blend),
        "test": evaluate_bundle_on_examples(scorer, split.test, blend_lambda=blend),
        "examples": len(examples),
    }
    payload["ndcg_at_10"] = (payload["test"] or payload["validation"]).get("ndcg_at_10", 0.0)
    return payload
