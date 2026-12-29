from __future__ import annotations

from datetime import datetime, timezone

from jellyfy_sr.db.models import Track
from jellyfy_sr.db.repositories import revive, tombstone


def test_tombstone_marks_row_unavailable_without_deleting_identity() -> None:
    track = Track(title="x", jellyfin_id="jf-1", available=True, retired_at=None)
    when = datetime(2026, 8, 14, tzinfo=timezone.utc)

    tombstone(track, when)

    assert track.available is False
    assert track.retired_at == when
    assert track.jellyfin_id == "jf-1"


def test_revive_clears_retirement() -> None:
    track = Track(title="x", jellyfin_id="jf-1", available=False, retired_at=datetime.now(timezone.utc))

    revive(track)

    assert track.available is True
    assert track.retired_at is None
