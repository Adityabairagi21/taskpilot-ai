"""Agent workspace: give an objective, watch the plan and timeline live, control the run."""
import streamlit as st

from agent.llm import LLMConfigError
from database import repository as repo
from ui.common import (DEMO_OBJECTIVE, badge, get_runner, page_header, render_plan, render_timeline, render_tool_log,
                       workflow_picker)

runner = get_runner()
page_header("Agent Workspace", "Describe an objective. The agent plans it, picks tools, executes step by step and "
                               "pauses for your approval on sensitive actions.")

with st.container(border=True):
    if "objective_text" not in st.session_state:
        st.session_state["objective_text"] = ""
    text = st.text_area("Objective", key="objective_text", height=110,
                        placeholder="e.g. Research the top 3 Indian EV makers, compare their models and save a report")
    c1, c2, _ = st.columns([1.1, 1.4, 3])
    if c1.button("🚀 Run agent", type="primary", use_container_width=True, disabled=not text.strip()):
        try:
            oid = runner.start(text)
            st.session_state["selected_workflow"] = oid
            st.toast("Workflow started", icon="🚀")
        except (ValueError, LLMConfigError) as exc:
            st.error(str(exc))
    if c2.button("✨ Load demo objective", use_container_width=True):
        st.session_state["objective_text"] = DEMO_OBJECTIVE
        st.rerun()

oid = workflow_picker("ws_pick")
if not oid:
    st.stop()


def controls(oid: str) -> None:
    obj = repo.get_objective(oid)
    running = runner.is_running(oid)
    cols = st.columns([2.2, 1, 1, 1, 1])
    cols[0].markdown(f'{badge(obj["status"])} &nbsp; <b>{obj["step_count"]}</b> steps', unsafe_allow_html=True)
    if cols[1].button("⏯ Resume", disabled=running or obj["status"] not in ("interrupted",), use_container_width=True,
                      help="Continue from the last saved checkpoint (after a restart or crash)."):
        try:
            runner.resume(oid)
            st.rerun()
        except ValueError as exc:
            st.error(str(exc))
    if cols[2].button("🔁 Retry failed", disabled=running or obj["status"] not in ("partial", "failed"),
                      use_container_width=True, help="Reset failed/skipped subtasks and run them again."):
        try:
            runner.retry_failed(oid)
            st.rerun()
        except ValueError as exc:
            st.error(str(exc))
    if cols[3].button("⏹ Cancel", disabled=obj["status"] in ("completed", "partial", "failed", "cancelled"),
                      use_container_width=True):
        runner.cancel(oid)
        st.rerun()
    if obj["status"] == "awaiting_approval":
        cols[4].page_link("ui/pages/approvals.py", label="Review ✋", use_container_width=True)


def live_view(oid: str) -> None:
    controls(oid)
    obj = repo.get_objective(oid)
    st.markdown(f"**Objective:** {obj['objective']}")
    plan_col, time_col = st.columns([1.15, 1])
    with plan_col:
        st.markdown("#### Execution plan")
        render_plan(oid)
    with time_col:
        st.markdown("#### Live timeline")
        render_timeline(oid)
    if obj["final_summary"]:
        st.markdown("#### Final execution report")
        with st.container(border=True):
            st.markdown(obj["final_summary"])


obj = repo.get_objective(oid)
active = runner.is_running(oid) or obj["status"] in ("planning", "running")
st.fragment(run_every=2 if active else None)(live_view)(oid)

st.markdown("#### Tool interaction log")
render_tool_log(oid, 60)
