"""Fetch artist and album tags from MusicBrainz and TheAudioDB, using the ids Jellyfin already holds."""

from __future__ import annotations

import logging
import time
from collections.abc import Callable
from datetime import datetime, timedelta
from typing import Any

import httpx
from sqlalchemy import select
from sqlalchemy.orm import Session

from jellyfy_sr import __version__
from jellyfy_sr.db.models import Album, Artist
from jellyfy_sr.db.repositories import utcnow

log = logging.getLogger(__name__)

MUSICBRAINZ_URL = "https://musicbrainz.org/ws/2/"
# 123 is TheAudioDB's public free key.
AUDIODB_URL = "https://www.theaudiodb.com/api/v1/json/123/"
# MusicBrainz allows one request per second, TheAudioDB's free key 30 per minute.
MUSICBRAINZ_INTERVAL_SECONDS = 1.1
AUDIODB_INTERVAL_SECONDS = 2.1
_MAX_TAGS = 10
# MusicBrainz often answers 503 "server busy", even within its rate limit.
_ATTEMPTS = 4
_BUSY = {429, 503}
_SOURCES = ("musicbrainz", "audiodb")
_TARGETS = (
    (Artist, "artist", "musicBrainzArtist"),
    (Album, "release-group", "musicBrainzReleaseGroup"),
)
_AUDIODB_TARGETS = {"artist": ("artist-mb.php", "artists"), "release-group": ("album-mb.php", "album")}


def pick_tags(payload: dict[str, Any]) -> list[str]:
    """Curated genres first, then community tags, each by vote count."""
    names: list[str] = []
    for key in ("genres", "tags"):
        rows = sorted(
            (row for row in payload.get(key) or [] if row.get("count", 0) > 0),
            key=lambda row: (-row["count"], row["name"]),
        )
        names.extend(row["name"] for row in rows)
    return list(dict.fromkeys(names))[:_MAX_TAGS]


def pick_audiodb_tags(record: dict[str, Any]) -> list[str]:
    """Genre is left out: Jellyfin's own AudioDB provider already imports it."""
    names = [record.get(key) for key in ("strStyle", "strMood", "strTheme")]
    if record.get("strSpeed"):
        names.append(f"{record['strSpeed']} tempo")
    return [name.strip() for name in names if name and name.strip()]


def _musicbrainz_tags(client: httpx.Client, resource: str, mbid: str) -> list[str]:
    response = client.get(f"{resource}/{mbid}", params={"inc": "genres+tags", "fmt": "json"})
    # An unknown or malformed id will not improve on retry.
    if response.status_code in {400, 404}:
        return []
    response.raise_for_status()
    return pick_tags(response.json())


def _audiodb_tags(client: httpx.Client, resource: str, mbid: str) -> list[str]:
    endpoint, key = _AUDIODB_TARGETS[resource]
    response = client.get(endpoint, params={"i": mbid})
    response.raise_for_status()
    records = (response.json() if response.content.strip() else {}).get(key)
    return pick_audiodb_tags(records[0]) if records else []


def _is_due(record: dict[str, Any] | None, refresh: bool, retry_empty_days: int) -> bool:
    """Never fetched, or came back empty and is old enough. Stored tags are never re-fetched."""
    if record is None:
        return True
    if record.get("tags"):
        return False
    return refresh or utcnow() - datetime.fromisoformat(record["fetchedAt"]) >= timedelta(days=retry_empty_days)


def enrich(
    session: Session,
    *,
    contact: str,
    limit: int | None = None,
    refresh: bool = False,
    retry_empty_days: int = 90,
    transport: httpx.BaseTransport | None = None,
    sleep: Callable[[float], None] = time.sleep,
) -> dict[str, int]:
    """Commits per item, so an interrupted run resumes where it stopped."""
    report = {"fetched": 0, "tagged": 0, "failed": 0}
    agent = f"jellyfy-sr/{__version__}"
    # The contact is only required by MusicBrainz, so TheAudioDB never receives it.
    sources = (
        ("musicbrainz", MUSICBRAINZ_URL, f"{agent} ( {contact} )", MUSICBRAINZ_INTERVAL_SECONDS, _musicbrainz_tags),
        ("audiodb", AUDIODB_URL, agent, AUDIODB_INTERVAL_SECONDS, _audiodb_tags),
    )
    for source, base_url, user_agent, interval, fetch in sources:
        headers = {"User-Agent": user_agent, "Accept": "application/json"}
        with httpx.Client(base_url=base_url, headers=headers, timeout=30, transport=transport) as client:
            for model, resource, id_key in _TARGETS:
                rows = session.scalars(select(model).where(model.available.is_(True)).order_by(model.id)).all()
                for row in rows:
                    metadata = row.extra_metadata or {}
                    mbid = (metadata.get("providerIds") or {}).get(id_key)
                    if not mbid or not _is_due(metadata.get(source), refresh, retry_empty_days):
                        continue
                    if limit is not None and report["fetched"] + report["failed"] >= limit:
                        return report
                    sleep(interval)
                    try:
                        for attempt in range(1, _ATTEMPTS + 1):
                            try:
                                tags = fetch(client, resource, mbid)
                                break
                            except httpx.HTTPStatusError as exc:
                                if attempt == _ATTEMPTS or exc.response.status_code not in _BUSY:
                                    raise
                                sleep(interval * 2**attempt)
                    except (httpx.HTTPError, ValueError) as exc:
                        log.warning("%s %s %s failed, will retry next run: %s", source, resource, mbid, exc)
                        report["failed"] += 1
                        continue
                    # A sync may have rewritten the row during a long run.
                    session.refresh(row)
                    record = {"tags": tags, "fetchedAt": utcnow().isoformat()}
                    row.extra_metadata = {**(row.extra_metadata or {}), source: record}
                    session.commit()
                    report["fetched"] += 1
                    report["tagged"] += bool(tags)
    return report


def external_tags(metadata: dict[str, Any] | None) -> list[str]:
    return [tag for source in _SOURCES for tag in ((metadata or {}).get(source) or {}).get("tags") or []]
