from __future__ import annotations

from pathlib import Path

from jellyfy_sr.jellyfin.media import hash_file, hash_file_timed, resolve_media_path, resolve_media_path_timed


def test_resolve_media_path_requires_configured_root(tmp_path: Path) -> None:
    root = tmp_path / "music"
    root.mkdir()
    track = root / "song.flac"
    track.write_bytes(b"abc")
    outside = tmp_path / "other.flac"
    outside.write_bytes(b"xyz")

    assert resolve_media_path(str(track), [str(root)]) == track.resolve()
    assert resolve_media_path(str(outside), [str(root)]) is None
    assert resolve_media_path(str(track), ["/does-not-exist"]) is None
    assert resolve_media_path(None, [str(root)]) is None


def test_resolve_media_path_remaps_jellyfin_prefix(tmp_path: Path) -> None:
    root = tmp_path / "media" / "music"
    track = root / "Kaaris" / "Or noir" / "Zoo.flac"
    track.parent.mkdir(parents=True)
    track.write_bytes(b"flac")

    found = resolve_media_path("/Media/Music/Kaaris/Or noir/Zoo.flac", [str(root)])
    assert found == track.resolve()
    assert resolve_media_path(r"D:\Media\Music\Kaaris\Or noir\Zoo.flac", [str(root)]) == track.resolve()


def test_inspect_media_roots_reports_empty_and_files(tmp_path: Path) -> None:
    from jellyfy_sr.jellyfin.media import inspect_media_roots

    empty = tmp_path / "empty"
    empty.mkdir()
    filled = tmp_path / "filled"
    (filled / "Artist").mkdir(parents=True)
    (filled / "Artist" / "song.mp3").write_bytes(b"x")

    blank = inspect_media_roots([str(empty)])
    assert blank["filesVisible"] == 0
    assert blank["empty"] is True
    seen = inspect_media_roots([str(filled)])
    assert seen["empty"] is False
    assert seen["roots"][0]["topLevel"] == ["Artist"]


def test_file_fingerprint_raises_oserror_on_unreadable(tmp_path: Path, monkeypatch) -> None:
    from jellyfy_sr.jellyfin.media import file_fingerprint

    path = tmp_path / "song.flac"
    path.write_bytes(b"x")

    def boom(self):
        raise OSError(5, "Input/output error")

    monkeypatch.setattr(Path, "stat", boom)
    try:
        file_fingerprint(path)
        raised = False
    except OSError:
        raised = True
    assert raised is True


def test_resolve_media_path_timed_gives_up(monkeypatch) -> None:
    import time

    from jellyfy_sr.jellyfin import media as media_mod

    def hang(_path, _roots):
        time.sleep(5)
        return None

    monkeypatch.setattr(media_mod, "resolve_media_path", hang)
    started = time.monotonic()
    assert resolve_media_path_timed("/Media/Music/x.flac", ["/media/music"], timeout_s=0.2) is None
    assert time.monotonic() - started < 1.5


def test_hash_file_timed_raises_on_timeout(tmp_path: Path, monkeypatch) -> None:
    import time

    from jellyfy_sr.jellyfin import media as media_mod

    path = tmp_path / "song.flac"
    path.write_bytes(b"x")

    def hang(_path, **_kwargs):
        time.sleep(5)
        return "deadbeef"

    monkeypatch.setattr(media_mod, "hash_file", hang)
    try:
        hash_file_timed(path, timeout_s=0.2)
        raised = False
    except TimeoutError:
        raised = True
    assert raised is True


def test_hash_file_is_stable(tmp_path: Path) -> None:
    path = tmp_path / "song.flac"
    path.write_bytes(b"same-bytes")
    assert hash_file(path) == hash_file(path)
    assert len(hash_file(path)) == 64
