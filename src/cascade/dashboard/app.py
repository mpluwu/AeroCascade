"""OCC dashboard (T4.7): the pages of chapter 09 section 1 behind one navigation.

Run with ``python -m cascade.dashboard``. Streamlit runs this file on every interaction; each page
re-reads its data every ``dashboard.refresh_seconds`` through a fragment
(``cascade.dashboard.views``), so only the data part re-renders while a controller reads. The look
is in ``.streamlit/config.toml`` next to this file and in ``cascade.dashboard.style``.
"""

from __future__ import annotations

import streamlit as st

from cascade.dashboard import style, views

st.set_page_config(page_title="Cascade OCC", page_icon="✈️", layout="wide")
st.html(style.CSS)
st.navigation(views.pages(), position="top").run()
