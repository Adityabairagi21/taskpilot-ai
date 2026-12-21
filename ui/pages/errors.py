"""Error monitoring and retry controls."""
import pandas as pd
import streamlit as st

from database import repository as repo
from ui.common import get_runner, kpi_row, page_header

runner = get_runner()
page_header("Errors & Recovery", "Every failure the agent hit, what was done about it, and manual retry controls.")

errors = repo.get_errors(limit=1000)
by_type: dict[str, int] = {}
for e in errors:
    by_type[e["error_type"]] = by_type.get(e["error_type"], 0) + 1
kpi_row([("Errors recorded", len(errors), ""),
         ("Automatic retries", sum(1 for e in errors if (e["recovery_action"] or "").startswith("automatic retry")), ""),
         ("Invalid arguments fixed", by_type.get("invalid_arguments", 0), "returned to the model"),
         ("Task recoveries", sum(1 for e in errors if e["error_type"] == "task_failed"), "LLM-chosen strategy")])

st.markdown("#### Workflows that need attention")
stuck = [o for o in repo.list_objectives() if o["status"] in ("failed", "partial", "interrupted")]
if not stuck:
    st.success("No failed, partial or interrupted workflows.")
for o in stuck:
    c1, c2, c3 = st.columns([4, 1, 1])
    c1.markdown(f"**{o['title']}** · `{o['status']}`  \n<small>{o['created_at']}</small>", unsafe_allow_html=True)
    if o["status"] == "interrupted":
        if c2.button("⏯ Resume", key=f"res{o['id']}", use_container_width=True):
            try:
                runner.resume(o["id"])
                st.rerun()
            except ValueError as exc:
                st.error(str(exc))
    else:
        if c2.button("🔁 Retry failed", key=f"rt{o['id']}", use_container_width=True):
            try:
                runner.retry_failed(o["id"])
                st.rerun()
            except ValueError as exc:
                st.error(str(exc))
    if c3.button("Open", key=f"op{o['id']}", use_container_width=True):
        st.session_state["selected_workflow"] = o["id"]
        st.switch_page("ui/pages/workspace.py")

st.markdown("#### Error log")
if not errors:
    st.caption("No errors recorded.")
else:
    kinds = sorted(by_type)
    chosen = st.multiselect("Error types", kinds, default=kinds)
    st.dataframe(pd.DataFrame([{"Time": e["created_at"], "Workflow": e["objective_title"], "Subtask": e["task_key"],
                                "Tool": e["tool_name"], "Type": e["error_type"], "Attempt": e["attempt"],
                                "Message": e["message"], "Recovery action": e["recovery_action"]}
                               for e in errors if e["error_type"] in chosen]),
                 hide_index=True, use_container_width=True)
