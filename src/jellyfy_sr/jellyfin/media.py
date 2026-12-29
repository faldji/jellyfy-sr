"""Resolve Jellyfin media paths against configured local roots."""

from __future__ import annotations

import hashlib
import threading
from pathlib import Path
from typing import Any


def _path_parts(raw: str) -> list[str]:
    text = raw.strip().replace("\\", "/")
    if len(text) >= 2 and text[1] == ":":
        text = text[2:]
    return [part for part in text.split("/") if part and part not in {".", ".."}]


def _under_root(candidate: Path, root: Path) -> bool:
    return candidate == root or root in candidate.parents


def _existing_file(candidate: Path, root: Path) -> Path | None:
    try:
        resolved = candidate.resolve()
    except OSError:
        return None
    if resolved.is_file() and _under_root(resolved, root):
        return resolved
    return None


def _run_timed(fn, timeout_s: float):
    """Run ``fn`` in a daemon thread; return None if it does not finish."""
    box: list[object] = []

    def work() -> None:
        try:
            box.append(("ok", fn()))
        except BaseException as exc:
            box.append(("err", exc))

    thread = threading.Thread(target=work, daemon=True)
    thread.start()
    thread.join(timeout_s)
    if not box:
        return None
    kind, value = box[0]
    if kind == "err":
        raise value
    return value


def resolve_media_path_timed(
    jellyfin_path: str | None,
    roots: list[str],
    *,
    timeout_s: float = 2.0,
) -> Path | None:
    """Like resolve_media_path, but give up if the mount blocks."""
    try:
        found = _run_timed(lambda: resolve_media_path(jellyfin_path, roots), timeout_s)
    except OSError:
        return None
    return found if isinstance(found, Path) else None


def hash_file_timed(path: Path, *, timeout_s: float = 20.0) -> str:
    """Hash a file, or raise TimeoutError if the mount blocks."""
    result = _run_timed(lambda: hash_file(path), timeout_s)
    if result is None:
        raise TimeoutError(f"hash timed out after {timeout_s}s")
    return str(result)


def resolve_media_path(jellyfin_path: str | None, roots: list[str]) -> Path | None:
    """Return the local file if it exists under a configured media root.

    Jellyfin paths are often the remote layout (``/Media/Music/Artist/Album/track.flac``)
    while this process sees the same files under ``/media/music``. Try the path as-is,
    then every suffix joined onto each configured root, longest first.
    """
    if not jellyfin_path:
        return None
    resolved_roots: list[Path] = []
    for root in roots:
        try:
            resolved_roots.append(Path(root).resolve())
        except OSError:
            continue
    if not resolved_roots:
        return None

    try:
        direct = Path(jellyfin_path).resolve()
    except OSError:
        direct = None
    if direct is not None and direct.is_file():
        for root in resolved_roots:
            if _under_root(direct, root):
                return direct

    parts = _path_parts(jellyfin_path)
    if not parts:
        return None
    for start in range(len(parts)):
        rel = Path(*parts[start:])
        for root in resolved_roots:
            found = _existing_file(root / rel, root)
            if found is not None:
                return found
    return None


def _peek_root(root: str) -> dict[str, Any]:
    """exists / top-level names only. Never walk the tree (SMB mounts hang)."""
    info: dict[str, Any] = {
        "root": root,
        "exists": False,
        "isDir": False,
        "files": None,
        "topLevel": [],
        "hung": False,
    }
    try:
        path = Path(root)
        info["exists"] = path.exists()
        info["isDir"] = path.is_dir()
        if info["isDir"]:
            kids = sorted(path.iterdir(), key=lambda item: item.name.lower())
            info["topLevel"] = [item.name for item in kids[:12]]
            info["files"] = 0 if not kids else None
    except OSError:
        pass
    return info


def inspect_media_roots(roots: list[str], *, timeout_s: float = 0.4) -> dict[str, Any]:
    """Admin peek only. Does not walk or count files under a network mount."""
    inspected: list[dict[str, Any]] = []
    for root in roots:
        box: list[dict[str, Any]] = []

        def work(target: str = root) -> None:
            box.append(_peek_root(target))

        thread = threading.Thread(target=work, daemon=True)
        thread.start()
        thread.join(timeout_s)
        if box:
            inspected.append(box[0])
        else:
            inspected.append(
                {
                    "root": root,
                    "exists": False,
                    "isDir": False,
                    "files": None,
                    "topLevel": [],
                    "hung": True,
                }
            )
    empty = all(row.get("hung") or (row.get("exists") and row.get("isDir") and not row.get("topLevel")) for row in inspected)
    hung = any(row.get("hung") for row in inspected)
    visible = 0 if empty and not hung else None
    return {
        "roots": inspected,
        "filesVisible": visible,
        "truncated": False,
        "empty": empty,
        "hung": hung,
    }


def hash_file(path: Path, *, chunk_size: int = 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while True:
            chunk = handle.read(chunk_size)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest()


def file_fingerprint(path: Path) -> tuple[int, int]:
    stat = path.stat()
    return stat.st_size, int(stat.st_mtime_ns)
