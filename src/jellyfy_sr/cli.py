"""Command-line interface: sync, outcomes, dataset, train, evaluate, model."""

from __future__ import annotations

import argparse
import json
import logging
import sys
from dataclasses import asdict
from pathlib import Path

from jellyfy_sr.config import get_settings
from jellyfy_sr.db.session import session_scope
from jellyfy_sr.jobs.embeddings import run_embeddings
from jellyfy_sr.jobs.enrichment import run_enrichment
from jellyfy_sr.jobs.outcomes import run_outcomes
from jellyfy_sr.jobs.sync import run_sync
from jellyfy_sr.models.registry import ModelRegistry
from jellyfy_sr.training.dataset import build_dataset, write_dataset
from jellyfy_sr.training.evaluate import run_evaluate
from jellyfy_sr.training.train import run_train


def main(argv: list[str] | None = None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    parser = argparse.ArgumentParser(prog="jellyfy")
    sub = parser.add_subparsers(dest="command", required=True)
    sync = sub.add_parser("sync", help="Synchronize the local projection from Jellyfin")
    sync.add_argument("--full", action="store_true", help="Force a full library scan")
    enrich_parser = sub.add_parser("enrich", help="Fetch artist and album tags from MusicBrainz and TheAudioDB")
    enrich_parser.add_argument(
        "--contact", default=None, help="Email or URL MusicBrainz requires; default: JELLYFY_ENRICHMENT__CONTACT"
    )
    enrich_parser.add_argument("--limit", type=int, default=None, help="Max lookups in this run")
    enrich_parser.add_argument("--refresh", action="store_true", help="Also retry all empty results now")
    embeddings = sub.add_parser("embeddings", help="Build audio (CLAP), metadata, and taste embeddings")
    embeddings.add_argument("--full", action="store_true", help="Recompute even when unchanged")
    embeddings.add_argument("--no-audio", action="store_true", help="Skip CLAP audio embedding")
    embeddings.add_argument("--limit", type=int, default=None, help="Max audio files to process")
    outcomes = sub.add_parser("outcomes", help="Recompute recommendation outcomes from raw events")
    outcomes.add_argument(
        "--full", action="store_true", help="Recompute all of them, after changing the outcome rules or settings"
    )

    dataset = sub.add_parser("dataset", help="Training dataset commands")
    dataset_sub = dataset.add_subparsers(dest="dataset_command", required=True)
    dataset_build = dataset_sub.add_parser("build", help="Build a point-in-time JSONL dataset")
    dataset_build.add_argument("--output", type=Path, default=None)

    train = sub.add_parser("train", help="Train auxiliaries + LambdaRank and evaluate")
    train.add_argument("--promote", action="store_true", help="Promote if NDCG@10 beats the active model")
    train.add_argument("--dry-run", action="store_true", help="Evaluate without writing artifacts")
    train.add_argument("--sync", action="store_true", help="Run Jellyfin sync before training")

    evaluate = sub.add_parser("evaluate", help="Evaluate a saved bundle on the held-out split")
    evaluate.add_argument("--version", default=None, help="Bundle id; default is the active bundle")

    model = sub.add_parser("model", help="Model registry commands")
    model_sub = model.add_subparsers(dest="model_command", required=True)
    promote = model_sub.add_parser("promote", help="Promote an evaluated bundle")
    promote.add_argument("version")
    promote.add_argument("--force", action="store_true", help="Skip the NDCG@10 gate")
    model_sub.add_parser("rollback", help="Restore the previous active bundle")

    args = parser.parse_args(argv)

    if args.command == "sync":
        try:
            report = run_sync(full=args.full)
        except Exception as exc:
            print(f"sync failed: {exc}")
            return 1
        if report is None:
            print("sync skipped: jellyfin api token is not configured")
            return 1
        print(json.dumps(asdict(report), indent=2))
        return 0
    if args.command == "enrich":
        report = run_enrichment(contact=args.contact, limit=args.limit, refresh=args.refresh)
        if report is None:
            print("Not run: no contact, or another enrichment is in progress", file=sys.stderr)
            return 1
        print(json.dumps(report))
        return 0
    if args.command == "embeddings":
        report = run_embeddings(full=args.full, audio=not args.no_audio, limit=args.limit)
        print(json.dumps(asdict(report), indent=2, default=str))
        return 1 if report.audio_failed else 0
    if args.command == "outcomes":
        updated = run_outcomes(full=args.full)
        print(json.dumps({"updated": updated}))
        return 0
    if args.command == "dataset" and args.dataset_command == "build":
        settings = get_settings()
        output = args.output or Path(settings.training.models_dir) / "metadata" / "dataset.jsonl"
        with session_scope() as session:
            examples = build_dataset(session, settings)
        count = write_dataset(examples, output)
        print(json.dumps({"examples": count, "output": str(output)}))
        return 0
    if args.command == "train":
        report = run_train(promote=args.promote, dry_run=args.dry_run, sync=args.sync)
        print(json.dumps(asdict(report), indent=2, default=str))
        return 0 if report.status != "error" else 1
    if args.command == "evaluate":
        payload = run_evaluate(version=args.version)
        print(json.dumps(payload, indent=2, default=str))
        return 0 if payload.get("status") in {"ok", "skipped"} else 1
    if args.command == "model" and args.model_command == "promote":
        settings = get_settings()
        with session_scope() as session:
            try:
                result = ModelRegistry(session, settings).promote(args.version, force=args.force)
            except KeyError as exc:
                print(json.dumps({"promoted": False, "version": args.version, "reason": str(exc)}))
                return 1
        print(json.dumps(asdict(result), indent=2))
        return 0 if result.promoted else 1
    if args.command == "model" and args.model_command == "rollback":
        settings = get_settings()
        with session_scope() as session:
            result = ModelRegistry(session, settings).rollback()
        print(json.dumps(asdict(result), indent=2))
        return 0 if result.promoted else 1
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
