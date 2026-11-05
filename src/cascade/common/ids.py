"""Deterministic identifiers: the same facts always produce the same id (golden rule 5).

Downstream sinks insert with ``ON CONFLICT DO NOTHING``, and a restarted processor re-emits what it
emitted before. Duplicates disappear only because a re-emitted record gets the identical id, so
these formats can never change without orphaning existing rows. ``tests/unit/test_ids.py`` locks
them with golden values.
"""

from __future__ import annotations

import re
import uuid
from datetime import date, datetime

from cascade.common.timeutils import to_iso_utc

# A fixed literal, not a value computed at import: changing it would change every id ever issued.
# It was generated once as uuid5(NAMESPACE_DNS, "cascade.yzv448e.itu.edu.tr").
NAMESPACE = uuid.UUID("7ea521dd-e4ec-5d85-b870-735355142ac0")

_HHMM = re.compile(r"[0-9]{4}")


def flight_id(
    flight_date: date | str,
    carrier: str,
    flight_number: int | str,
    origin: str,
    dest: str,
    crs_dep_hhmm: str,
) -> str:
    """Build the readable flight key, unique per scheduled departure.

    ``crs_dep_hhmm`` must be four digits. It is a string because an integer would lose the leading
    zero of ``0905``, which would give the same flight a second id. Only the digit count is checked,
    not the clock range, because BTS uses ``2400`` for midnight at the end of the day.

    ``flight_date`` is BTS's local calendar date, as a ``date`` or an ISO string. A ``datetime`` is
    refused, naive or aware, including a pandas ``Timestamp``. One instant falls on two calendar
    dates in two zones, so taking the date from a datetime could give one flight a second id that
    never matches the BTS one, and nothing would fail until rows stopped joining. A caller holding a
    datetime has to say which date it means, for example with ``.date()``.
    """
    if not _HHMM.fullmatch(crs_dep_hhmm):
        raise ValueError(f"crs_dep_hhmm must be 4 digits, got {crs_dep_hhmm!r}")
    if isinstance(flight_date, datetime):
        raise ValueError(
            f"flight_date must be a date or an ISO date string, not a naive or aware datetime, "
            f"got {flight_date!r}"
        )
    if isinstance(flight_date, str):
        flight_date = date.fromisoformat(flight_date)
    return f"{flight_date.isoformat()}_{carrier}_{flight_number}_{origin}_{dest}_{crs_dep_hhmm}"


def event_id(event_type: str, entity_key: str, event_time: datetime) -> str:
    """Identify one event, so rebuilding the log gives identical ids."""
    return str(uuid.uuid5(NAMESPACE, f"{event_type}|{entity_key}|{to_iso_utc(event_time)}"))


def request_id(sim_run_id: str, flight_id: str, snapshot_time: datetime, trigger: str) -> str:
    """Identify one scoring request, before a model is chosen (chapter 06 section 1)."""
    return str(
        uuid.uuid5(NAMESPACE, f"{sim_run_id}|{flight_id}|{to_iso_utc(snapshot_time)}|{trigger}")
    )


def prediction_id(
    sim_run_id: str,
    flight_id: str,
    snapshot_time: datetime,
    trigger: str,
    model_version: str | int,
    alias: str,
) -> str:
    """Identify one prediction; champion and shadow rows differ through version and alias."""
    name = f"{sim_run_id}|{flight_id}|{to_iso_utc(snapshot_time)}|{trigger}|{model_version}|{alias}"
    return str(uuid.uuid5(NAMESPACE, name))
