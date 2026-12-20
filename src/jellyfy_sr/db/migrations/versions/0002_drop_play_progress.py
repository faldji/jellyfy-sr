"""Drop the unused PLAY_PROGRESS listening event type.

Revision ID: 0002_drop_play_progress
Revises: 0001_initial_schema
Create Date: 2026-12-20
"""

from __future__ import annotations

from typing import Sequence, Union

from alembic import op

revision: str = "0002_drop_play_progress"
down_revision: Union[str, None] = "0001_initial_schema"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None

_NEW = """
CREATE TYPE behavior.listening_event_type AS ENUM (
    'PLAY_START',
    'PLAY_COMPLETE',
    'SKIP',
    'PAUSE',
    'RESUME',
    'REPLAY',
    'FAVORITE',
    'UNFAVORITE'
)
"""

_OLD = """
CREATE TYPE behavior.listening_event_type AS ENUM (
    'PLAY_START',
    'PLAY_PROGRESS',
    'PLAY_COMPLETE',
    'SKIP',
    'PAUSE',
    'RESUME',
    'REPLAY',
    'FAVORITE',
    'UNFAVORITE'
)
"""


def _swap(create_sql: str) -> None:
    op.execute("DELETE FROM behavior.listening_events WHERE event_type::text = 'PLAY_PROGRESS'")
    op.execute("ALTER TYPE behavior.listening_event_type RENAME TO listening_event_type_old")
    op.execute(create_sql)
    op.execute(
        """
        ALTER TABLE behavior.listening_events
            ALTER COLUMN event_type TYPE behavior.listening_event_type
            USING event_type::text::behavior.listening_event_type
        """
    )
    op.execute("DROP TYPE behavior.listening_event_type_old")


def upgrade() -> None:
    _swap(_NEW)


def downgrade() -> None:
    op.execute("ALTER TYPE behavior.listening_event_type RENAME TO listening_event_type_old")
    op.execute(_OLD)
    op.execute(
        """
        ALTER TABLE behavior.listening_events
            ALTER COLUMN event_type TYPE behavior.listening_event_type
            USING event_type::text::behavior.listening_event_type
        """
    )
    op.execute("DROP TYPE behavior.listening_event_type_old")
