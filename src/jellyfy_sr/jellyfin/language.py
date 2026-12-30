"""Lyrics language and artist country, both read from the local Jellyfin server."""

from __future__ import annotations

import logging
import re
from typing import Any

import httpx
from sqlalchemy.orm import Session

from jellyfy_sr.db.repositories import LibraryRepository
from jellyfy_sr.jellyfin.client import JellyfinClient

log = logging.getLogger(__name__)

# Frequent words that one language has and the others mostly do not.
_STOPWORDS = {
    "en": "the you and it that my is of your with got for like what this don ain know get they we but just".split(),
    "fr": "je tu il nous vous est les des une pas que qui dans pour avec mais mon mes suis sont ça ouais moi toi".split(),
    "es": "el los las yo pero una estoy quiero porque como muy tengo más eres cuando".split(),
    "de": "ich und nicht das ist mit auf ein mein wir aber wenn dich mich".split(),
    "it": "che non sono gli perché questo della io più anche sei".split(),
    "pt": "não você uma eu meu minha isso tá pra nós".split(),
}
_WORD = re.compile(r"[^\W\d_]+")
_MIN_HITS = 12
_MIN_SHARE = 0.6

_COUNTRIES = {
    "algeria": "DZ",
    "australia": "AU",
    "belgium": "BE",
    "brazil": "BR",
    "cameroon": "CM",
    "canada": "CA",
    "colombia": "CO",
    "côte d'ivoire": "CI",
    "england": "GB",
    "finland": "FI",
    "france": "FR",
    "germany": "DE",
    "italy": "IT",
    "jamaica": "JM",
    "japan": "JP",
    "mali": "ML",
    "morocco": "MA",
    "netherlands": "NL",
    "nigeria": "NG",
    "norway": "NO",
    "puerto rico": "PR",
    "scotland": "GB",
    "senegal": "SN",
    "south africa": "ZA",
    "south korea": "KR",
    "spain": "ES",
    "sweden": "SE",
    "switzerland": "CH",
    "u.s.": "US",
    "uk": "GB",
    "united kingdom": "GB",
    "united states": "US",
    "usa": "US",
}


def detect_language(text: str) -> str | None:
    words = _WORD.findall(text.casefold())
    hits = {code: 0 for code in _STOPWORDS}
    for word in words:
        for code, stopwords in _STOPWORDS.items():
            if word in stopwords:
                hits[code] += 1
    best = max(hits, key=hits.__getitem__)
    total = sum(hits.values())
    if hits[best] < _MIN_HITS or hits[best] / total < _MIN_SHARE:
        return None
    return best


def country_code(locations: list[str]) -> str | None:
    """Jellyfin lists places such as "Detroit, Michigan, USA"; the last part names the country."""
    for location in locations:
        code = _COUNTRIES.get(location.rsplit(",", 1)[-1].strip().casefold())
        if code:
            return code
    return None


def annotate_library(session: Session, client: JellyfinClient, *, page_size: int = 200) -> dict[str, int]:
    """Store what is new since the last run. Commits per page, so a stopped run resumes."""
    report = {"countries": 0, "languages": 0, "failed": 0}
    repo = LibraryRepository(session)
    info = client.system_info()
    server = repo.upsert_server(info.id, info.name)
    for item_type in ("MusicArtist", "Audio"):
        start = 0
        while True:
            page = client.page_items(item_type, start_index=start, limit=page_size)
            for item in page.items:
                if item_type == "MusicArtist":
                    code = country_code(item.production_locations)
                    row = repo.get_artist_by_jellyfin_id(server.id, item.id) if code else None
                    if row is not None and (row.extra_metadata or {}).get("country") != code:
                        _store(row, "country", code)
                        report["countries"] += 1
                    continue
                row = repo.get_track_by_jellyfin_id(server.id, item.id) if item.has_lyrics else None
                if row is None or "language" in (row.extra_metadata or {}):
                    continue
                try:
                    lines = client.lyrics(item.id)
                except httpx.HTTPError as exc:
                    log.warning("Lyrics for %s failed, will retry next run: %s", item.id, exc)
                    report["failed"] += 1
                    continue
                # A null records that these lyrics were read and stayed undecided.
                language = detect_language("\n".join(lines))
                _store(row, "language", language)
                report["languages"] += language is not None
            session.commit()
            if page.done:
                break
            start = page.next_index
    return report


def _store(row: Any, key: str, value: str | None) -> None:
    row.extra_metadata = {**(row.extra_metadata or {}), key: value}
