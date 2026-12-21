"""Overview analytics across all workflows."""
import altair as alt
import pandas as pd
import streamlit as st

from database import repository as repo
from ui.common import badge, esc, kpi_row, page_header

page_header("Dashboard", "How the agent has been working: workflows, tools, approvals and recovery.")
s = repo.stats()
rate = f"{round(100 * s['tool_success'] / s['tool_calls'])}% succeeded" if s["tool_calls"] else ""
kpi_row([
    ("Workflows", s["objectives"], f"{s['completed']} completed · {s['running']} running"),
    ("Subtasks done", f"{s['subtasks_done']}/{s['subtasks_total']}", "across all plans"),
    ("Tool calls", s["tool_calls"], rate),
    ("Pending approvals", s["awaiting"], f"{s['approvals_approved']} approved · {s['approvals_rejected']} rejected"),
    ("Errors handled", s["errors"], f"{s['recovered']} with a recovery action"),
    ("Reports", s["reports"], "PDF reports generated"),
])

SERIES = "#5b9cf0"  # one series → one hue
left, right = st.columns([3, 2])
with left:
    st.markdown("#### Tool usage")
    usage = pd.DataFrame(repo.tool_usage())
    if usage.empty:
        st.caption("No tool calls yet.")
    else:
        usage = usage.rename(columns={"tool_name": "Tool", "calls": "Calls", "ok": "Succeeded", "failed": "Failed",
                                      "avg_ms": "Avg ms"})
        chart = (alt.Chart(usage).mark_bar(color=SERIES, cornerRadiusEnd=4, size=14)
                 .encode(x=alt.X("Calls:Q", title=None, axis=alt.Axis(tickMinStep=1, grid=True)),
                         y=alt.Y("Tool:N", sort="-x", title=None),
                         tooltip=["Tool", "Calls", "Succeeded", "Failed", "Avg ms"])
                 .properties(height=max(160, 30 * len(usage))))
        st.altair_chart(chart, use_container_width=True)
        with st.expander("Table view"):
            st.dataframe(usage, hide_index=True, use_container_width=True)
with right:
    st.markdown("#### Workflows by status")
    sb = repo.status_breakdown()
    if not sb:
        st.caption("No workflows yet.")
    for row in sb:
        st.markdown(f'<div class="tp-pill-row">{badge(row["status"])}<b>{row["n"]}</b></div>', unsafe_allow_html=True)

st.markdown("#### Recent workflows")
objs = repo.list_objectives(15)
if not objs:
    st.info("Nothing here yet — open **Agent Workspace** and run the demo objective.")
for o in objs:
    tasks = repo.get_subtasks(o["id"])
    done = sum(t["status"] == "completed" for t in tasks)
    st.markdown(
        f'<div class="tp-task"><div class="tp-task-head"><span class="tp-task-id">{esc(o["id"])}</span>'
        f'<span class="tp-task-title">{esc(o["title"])}</span>{badge(o["status"])}</div>'
        f'<div class="tp-task-meta">{esc(o["created_at"])} · {done}/{len(tasks)} subtasks · {o["step_count"]} steps · '
        f'{esc(o["model"] or "")}</div></div>', unsafe_allow_html=True)
