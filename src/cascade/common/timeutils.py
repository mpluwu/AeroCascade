"""UTC helpers that make golden rule 3 ("UTC everywhere, tz-aware") hard to break.

A naive datetime has no defined instant: BTS local times and Kafka UTC times look identical once the
offset is gone, and guessing silently shifts point-in-time checks by hours. So every function here
raises on naive input instead of assuming a zone.
"""

from __future__ import annotations

from datetime import UTC, datetime, timedelta

_EPOCH = datetime(1970, 1, 1, tzinfo=UTC)
_MILLISECOND = timedelta(milliseconds=1)


def utc_now() -> datetime:
    """Return the current instant as a tz-aware UTC datetime."""
    return datetime.now(UTC)


def ensure_utc(dt: datetime) -> datetime:
    """Convert an aware datetime to UTC; raise ``ValueError`` on a naive one rather than guess."""
    if dt.tzinfo is None or dt.utcoffset() is None:
        raise ValueError(f"naive datetime rejected, a time zone is required: {dt!r}")
    return dt.astimezone(UTC)


def parse_utc(text: str) -> datetime:
    """Parse ISO 8601 text with ``Z`` or an offset into UTC; raise ``ValueError`` on naive text."""
    return ensure_utc(datetime.fromisoformat(text))


def to_iso_utc(dt: datetime) -> str:
    """Render the one canonical text form of an instant: always UTC, microseconds and ``Z``.

    Ids hash this string, so the same instant has to give the same text whatever offset it arrived
    in. The width is fixed rather than dropping zero microseconds, for two reasons: there is no
    second spelling of an instant, and sorting the strings sorts them by time.
    """
    return ensure_utc(dt).isoformat(timespec="microseconds").replace("+00:00", "Z")


def to_epoch_ms(dt: datetime) -> int:
    """Return integer milliseconds since the epoch, for the ``available_at_ms`` Kafka header.

    It uses integer arithmetic because ``dt.timestamp() * 1000`` goes through a float, which can
    land just below a whole millisecond and shift the header by 1 ms. Sub-millisecond parts floor.
    """
    return (ensure_utc(dt) - _EPOCH) // _MILLISECOND


def from_epoch_ms(ms: int) -> datetime:
    """Return the UTC datetime for epoch milliseconds, the exact inverse of ``to_epoch_ms``."""
    return _EPOCH + timedelta(milliseconds=ms)


def month_range(start: str, end: str) -> list[str]:
    """List the ``YYYY-MM`` months from ``start`` to ``end``, both included.

    An inverted range raises rather than returning nothing: a pipeline step that quietly does no
    work looks exactly like one that finished.
    """
    first_year, first_month = _year_month(start)
    last_year, last_month = _year_month(end)
    first, last = first_year * 12 + first_month - 1, last_year * 12 + last_month - 1
    if last < first:
        raise ValueError(f"month range is inverted: {start} to {end}")
    return [f"{index // 12:04d}-{index % 12 + 1:02d}" for index in range(first, last + 1)]


def month_start(month: str) -> datetime:
    """Return the first instant of a ``YYYY-MM`` month in UTC."""
    year, number = _year_month(month)
    return datetime(year, number, 1, tzinfo=UTC)


def next_month_start(month: str) -> datetime:
    """Return the first instant after a ``YYYY-MM`` month in UTC."""
    year, number = _year_month(month)
    return datetime(year + number // 12, number % 12 + 1, 1, tzinfo=UTC)


def _year_month(text: str) -> tuple[int, int]:
    """Parse ``YYYY-MM``; raise ``ValueError`` on anything else."""
    parsed = datetime.strptime(text, "%Y-%m")
    return parsed.year, parsed.month
