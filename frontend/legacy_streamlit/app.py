"""Streamlit UI - Day 1 placeholder.

The real inbox / investigation / review screens are a Day 5 deliverable. For now this page
proves the container wiring: the UI reaches the API over HTTP only (it has no database access
and holds no secrets) and reports API readiness.
"""

from __future__ import annotations

import os

import httpx
import streamlit as st

API_BASE_URL = os.environ.get("API_BASE_URL", "http://localhost:8000").rstrip("/")

st.set_page_config(page_title="SupportLens", page_icon=":mag:", layout="wide")
st.title("SupportLens")
st.caption("Evidence-grounded multi-agent customer support resolution copilot")
st.info("UI placeholder (Day 1). Ticket inbox and investigation screens arrive on Day 5.")

try:
    response = httpx.get(f"{API_BASE_URL}/ready", timeout=5.0)
    payload = response.json()
    if response.status_code == 200:
        st.success("API is ready")
    else:
        st.warning("API is reachable but not ready")
    st.json(payload)
except (httpx.HTTPError, ValueError) as exc:
    st.error(f"API unreachable: {type(exc).__name__}")
