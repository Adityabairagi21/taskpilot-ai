"""TaskPilot AI — Streamlit entry point.  Run:  streamlit run app.py"""
from __future__ import annotations

import logging

import streamlit as st

from config import get_settings
from database import repository as repo
from ui.common import get_runner, load_css

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
st.set_page_config(page_title="TaskPilot AI", page_icon="🧭", layout="wide", initial_sidebar_state="auto")
load_css()
get_runner()  # create the runner once (also flags workflows that were interrupted by a restart)

pending = len(repo.get_approvals("pending"))
pages = [
    st.Page("ui/pages/dashboard.py", title="Dashboard", icon=":material/space_dashboard:", default=True),
    st.Page("ui/pages/workspace.py", title="Agent Workspace", icon=":material/smart_toy:"),
    st.Page("ui/pages/approvals.py", title=f"Approvals ({pending})" if pending else "Approvals",
            icon=":material/verified_user:"),
    st.Page("ui/pages/history.py", title="Memory & History", icon=":material/history:"),
    st.Page("ui/pages/errors.py", title="Errors & Recovery", icon=":material/healing:"),
    st.Page("ui/pages/reports.py", title="Reports & Files", icon=":material/description:"),
    st.Page("ui/pages/settings.py", title="Settings", icon=":material/tune:"),
]
nav = st.navigation(pages)

with st.sidebar:
    s = get_settings()
    st.markdown("### 🧭 TaskPilot AI")
    st.caption("Agentic workflow automation · LangGraph")
    st.markdown(f"**Model:** `{s.resolved_model}`  \n**Provider:** {s.llm_provider}")
    if pending:
        st.warning(f"{pending} action(s) waiting for your approval")

nav.run()
