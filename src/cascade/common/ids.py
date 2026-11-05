"""Deterministic identifiers: the same facts always produce the same id (golden rule 5).

Downstream sinks insert with ``ON CONFLICT DO NOTHING``, and a restarted processor re-emits what it
emitted before. Duplicates disappear only because a re-emitted record gets the identical id, so
these formats can never change without orphaning existing rows. ``tests/unit/test_ids.py`` locks
them with golden values.
"""

from __future__ import annotations

import operator
import re
import uuid
from datetime import date, datetime
from typing import SupportsIndex

from cascade.common.timeutils import to_iso_utc

# A fixed literal, not a value computed at import: changing it would change every id ever issued.
# It was generated once as uuid5(NAMESPACE_DNS, "cascade.yzv448e.itu.edu.tr").
NAMESPACE = uuid.UUID("7ea521dd-e4ec-5d85-b870-735355142ac0")

_HHMM = re.compile(r"[0-9]{4}")
_DIGITS = re.compile(r"[0-9]+")
_CODE = re.compile(r"[A-Z0-9]+")


def _canonical_flight_number(flight_number: SupportsIndex | str) -> int:
    """Return the flight number as an int, so ``123`` and ``"0123"`` cannot be two flights.

    A float is refused rather than rounded, whether it is a number or text. A pandas column with a
    missing value turns ``123`` into ``123.0``, and an id holding that would never join to the real
    one, with nothing failing. ``operator.index`` is what accepts ``numpy.int64``, which is what a
    pandas row holds and which is not an ``int``, while refusing every float. A bool passes it too,
    so it is refused by name.
    """
    if isinstance(flight_number, str):
        if _DIGITS.fullmatch(flight_number):
            return int(flight_number)
    elif not isinstance(flight_number, bool):
        try:
            number = operator.index(flight_number)
        except TypeError:
            pass
        else:
            if number >= 0:
                return number
    raise ValueError(f"flight_number must be an int or all digits, got {flight_number!r}")


def _checked_code(name: str, value: str) -> str:
    """Refuse a carrier or airport code that is not uppercase alphanumeric.

    Lowercase or a stray space would give one flight a second id, which fails only later, when rows
    stop joining. Converting it here would hide a bug in whatever produced the value.
    """
    if not isinstance(value, str) or not _CODE.fullmatch(value):
        raise ValueError(f"{name} must be uppercase letters and digits, got {value!r}")
    return value


def flight_id(
    flight_date: date | str,
    carrier: str,
    flight_number: SupportsIndex | str,
    origin: str,
    dest: str,
    crs_dep_hhmm: str,
) -> str:
    """Build the readable flight key, unique per scheduled departure.

    Every part is checked or brought to one form, because a second spelling of a flight would not
    raise anywhere: it would just stop joining. ``flight_number`` is an integer or all-digit text,
    and ``carrier``, ``origin`` and ``dest`` must be uppercase alphanumeric. See the helpers above.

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
    number = _canonical_flight_number(flight_number)
    carrier = _checked_code("carrier", carrier)
    origin = _checked_code("origin", origin)
    dest = _checked_code("dest", dest)
    return f"{flight_date.isoformat()}_{carrier}_{number}_{origin}_{dest}_{crs_dep_hhmm}"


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
