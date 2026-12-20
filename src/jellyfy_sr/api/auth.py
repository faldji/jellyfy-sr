"""Authenticate public routes with a Jellyfin MediaBrowser user token."""

from __future__ import annotations

import re
import time
from dataclasses import dataclass
from threading import Lock

import httpx
from fastapi import Depends, Header, HTTPException
from sqlalchemy import select
from sqlalchemy.orm import Session

from jellyfy_sr import __version__
from jellyfy_sr.api.deps import get_db
from jellyfy_sr.config import get_settings
from jellyfy_sr.db.models import User

_TOKEN_RE = re.compile(r'Token="([^"]+)"')
_CACHE_TTL_SECONDS = 60.0
_cache: dict[str, tuple[float, str]] = {}
_cache_lock = Lock()


@dataclass(frozen=True)
class AuthenticatedUser:
    user: User
    jellyfin_user_id: str


def parse_access_token(
    authorization: str | None = None,
    x_emby_token: str | None = None,
) -> str | None:
    if x_emby_token and x_emby_token.strip():
        return x_emby_token.strip()
    if not authorization:
        return None
    match = _TOKEN_RE.search(authorization)
    if match:
        return match.group(1)
    return None


def clear_auth_cache() -> None:
    with _cache_lock:
        _cache.clear()


def _cached_user_id(token: str) -> str | None:
    now = time.monotonic()
    with _cache_lock:
        hit = _cache.get(token)
        if hit is None:
            return None
        expires, user_id = hit
        if expires <= now:
            _cache.pop(token, None)
            return None
        return user_id


def _store_cache(token: str, user_id: str) -> None:
    with _cache_lock:
        _cache[token] = (time.monotonic() + _CACHE_TTL_SECONDS, user_id)


def jellyfin_auth_headers(token: str, authorization: str | None = None) -> dict[str, str]:
    """Headers Jellyfin still accepts.

    Jellyfin 12 dropped X-Emby-Token. Sync already sends MediaBrowser, so a
    working API key was not proof that Users/Me would accept the same token.
    """
    if authorization and _TOKEN_RE.search(authorization):
        media_browser = authorization
    else:
        media_browser = (
            f'MediaBrowser Client="Jellyfy SR", Device="jellyfy-sr", '
            f'DeviceId="jellyfy-sr", Version="{__version__}", Token="{token}"'
        )
    return {
        "Accept": "application/json",
        "Authorization": media_browser,
        "X-Emby-Token": token,
    }


def resolve_jellyfin_user_id(
    token: str,
    *,
    base_url: str,
    authorization: str | None = None,
    timeout: float = 5.0,
) -> str:
    cached = _cached_user_id(token)
    if cached is not None:
        return cached
    url = base_url.rstrip("/") + "/Users/Me"
    try:
        response = httpx.get(
            url,
            headers=jellyfin_auth_headers(token, authorization),
            timeout=timeout,
        )
    except httpx.HTTPError as exc:
        raise HTTPException(status_code=401, detail="jellyfin authentication unreachable") from exc
    if response.status_code != 200:
        raise HTTPException(status_code=401, detail="invalid jellyfin access token")
    payload = response.json()
    user_id = payload.get("Id") or payload.get("id")
    if not user_id:
        raise HTTPException(status_code=401, detail="invalid jellyfin access token")
    resolved = str(user_id)
    _store_cache(token, resolved)
    return resolved


def get_current_user(
    authorization: str | None = Header(default=None),
    x_emby_token: str | None = Header(default=None, alias="X-Emby-Token"),
    session: Session = Depends(get_db),
) -> AuthenticatedUser:
    token = parse_access_token(authorization, x_emby_token)
    if not token:
        raise HTTPException(status_code=401, detail="missing jellyfin access token")
    settings = get_settings()
    jellyfin_user_id = resolve_jellyfin_user_id(
        token,
        base_url=settings.jellyfin.base_url,
        authorization=authorization,
    )
    user = session.scalar(
        select(User).where(
            User.jellyfin_user_id == jellyfin_user_id,
            User.available.is_(True),
        )
    )
    if user is None:
        raise HTTPException(status_code=403, detail="user is not in the local projection")
    return AuthenticatedUser(user=user, jellyfin_user_id=jellyfin_user_id)
