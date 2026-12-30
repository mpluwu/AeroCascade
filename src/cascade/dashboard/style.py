"""The pages' look beyond the theme: cards on a grey page and one dark band with the run's facts.

Streamlit has no options for these. Containers are addressed by their keys (``st-key-...``), which
Streamlit documents as a stable hook for styles.
"""

from __future__ import annotations

from html import escape
from typing import Any, Final

import streamlit as st

from cascade.reporting.palette import SERIES_BLUE, TEXT, TEXT_SECONDARY

INK: Final = "#12263f"  # the header band
PAGE: Final = "#f3f5f8"
LINE: Final = "#dfe4ea"
CARD: Final = "card_"

CSS: Final = f"""<style>
[data-testid="stAppViewContainer"] {{background: {PAGE};}}
[data-testid="stMainBlockContainer"] {{padding: 4.2rem 2.2rem 2rem 2.2rem;}}
[data-testid="stHeading"] h1 {{padding: 0;}}
[data-testid="stHeading"] h3 {{padding: 0.1rem 0 0.4rem 0;}}
[data-testid="stMetricValue"] {{font-variant-numeric: tabular-nums; font-weight: 600;}}
[class*="st-key-{CARD}"] {{
  background: #ffffff; border: 1px solid {LINE}; border-radius: 12px; padding: 1rem 1.2rem;
}}
.st-key-band {{background: {INK}; border-radius: 12px; padding: 0.9rem 1.4rem;}}
.st-key-band h1, .st-key-band [data-testid="stMetricValue"] {{color: #ffffff;}}
.st-key-band [data-testid="stMetricLabel"] p, .st-key-band [data-testid="stCaptionContainer"],
.st-key-band [data-testid="stCaptionContainer"] p {{color: #c3d0df; opacity: 1;}}
[data-testid="stForm"] {{background: #ffffff; border-color: {LINE}; border-radius: 12px;}}
.st-key-at_risk_origin [data-baseweb="select"] > div,
.st-key-rotation_pick [data-baseweb="select"] > div,
.st-key-at_risk_origin [role="group"], .st-key-rotation_pick [role="group"] {{
  background: #ffffff; border: 1px solid {LINE};
}}
.stage {{display: flex; align-items: center; gap: 0.6rem; font-weight: 600; font-size: 1.05rem;
  color: {TEXT};}}
.stage b {{display: inline-flex; width: 1.6rem; height: 1.6rem; border-radius: 50%;
  align-items: center; justify-content: center; background: {SERIES_BLUE}; color: #fff;
  font-size: 0.85rem;}}
ul.facts {{margin: 0 !important; padding: 0 !important; list-style: none;
  font-size: 0.88rem; line-height: 1.35;}}
ul.facts li {{margin: 0; display: flex; justify-content: space-between; gap: 1rem;
  padding: 0.3rem 0; border-top: 1px solid {LINE};}}
.facts span {{color: {TEXT_SECONDARY};}}
.facts em {{font-style: normal; font-weight: 600; text-align: right; color: {TEXT};}}
</style>"""


def card(name: str, **options: Any) -> Any:
    """Return a white card; ``name`` must be unique on the page."""
    return st.container(key=f"{CARD}{name}", **options)


def facts(rows: list[tuple[str, str]]) -> str:
    """Return label and value pairs as a compact list; the text is escaped."""
    items = "".join(f"<li><span>{escape(k)}</span><em>{escape(v)}</em></li>" for k, v in rows)
    return f'<ul class="facts">{items}</ul>'


def stage(number: int, title: str) -> str:
    """Return the numbered heading of a lifecycle card."""
    return f'<div class="stage"><b>{number}</b>{escape(title)}</div>'
