"""Agent memory and workflow history: plans, results, messages and the saved LangGraph state."""
import pandas as pd
import streamlit as st

from database import repository as repo
from ui.common import get_runner, page_header, render_plan, render_timeline, workflow_picker

runner = get_runner()
page_header("Memory & History", "Everything the agent stored: objectives, plans, subtask results, its messages and "
                                "the checkpointed graph state used to resume.")

objs = repo.list_objectives()
if objs:
    st.dataframe(pd.DataFrame([{"Id": o["id"], "Objective": o["title"], "Status": o["status"], "Steps": o["step_count"],
                                "Model": o["model"], "Started": o["created_at"], "Finished": o["finished_at"]}
                               for o in objs]), hide_index=True, use_container_width=True)
oid = workflow_picker("hist_pick")
if not oid:
    st.stop()

tab_plan, tab_msgs, tab_events, tab_state = st.tabs(["Plan & results", "Agent messages", "Event log",
                                                     "Checkpointed state"])
with tab_plan:
    render_plan(oid)
with tab_msgs:
    msgs = repo.get_messages(oid)
    if not msgs:
        st.caption("No messages stored.")
    for m in msgs:
        role = {"planner": "🗺️ planner", "assistant": "🧠 agent", "summary": "🏁 summary"}.get(m["role"], m["role"])
        with st.chat_message("assistant" if m["role"] != "user" else "user"):
            st.caption(f"{role} · {m['task_key'] or 'workflow'} · {m['created_at']}")
            if m["role"] == "planner":
                st.code(m["content"], language="json")
            else:
                st.markdown(m["content"])
with tab_events:
    render_timeline(oid, limit=500)
with tab_state:
    try:
        snap = runner.snapshot(oid)
        st.markdown(f"**Next node(s):** `{', '.join(snap['next']) or 'END'}`")
        values = dict(snap["values"])
        values["messages"] = f"{len(values.get('messages') or [])} messages for the current subtask"
        st.json(values, expanded=False)
        if snap["interrupts"]:
            st.warning("Paused at an approval interrupt:")
            st.json(snap["interrupts"])
    except Exception as exc:  # noqa: BLE001
        st.error(f"Could not read the checkpoint: {exc}")
