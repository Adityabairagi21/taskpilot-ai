"""Pending approval center + audit trail."""
import json

import pandas as pd
import streamlit as st

from database import repository as repo
from ui.common import esc, get_runner, page_header

runner = get_runner()
page_header("Approvals", "Sensitive actions wait here. Nothing runs until you approve; rejecting tells the agent "
                         "to continue without it.")

pending = repo.get_approvals("pending")
if not pending:
    st.success("No actions are waiting for approval.")
for a in pending:
    with st.container(border=True):
        st.markdown(
            f'<div class="tp-approval"><h4>✋ {esc(a["tool_name"])}</h4><div class="tp-reason">{esc(a["reason"])}</div>'
            f'<div class="tp-meta">Workflow <b>{esc(a["objective_title"])}</b> · subtask {esc(a["task_key"])} · '
            f'requested {esc(a["requested_at"])}</div></div>', unsafe_allow_html=True)
        st.markdown("**Proposed arguments**")
        st.json(json.loads(a["arguments"]))
        if a["tool_name"] == "send_email":
            draft_id = json.loads(a["arguments"]).get("draft_id", "")
            draft_path = runner.settings.output_dir / "emails" / f"{draft_id}.json"
            if draft_path.exists():
                d = json.loads(draft_path.read_text(encoding="utf-8"))
                st.markdown("**Email preview**")
                st.text(f"To: {', '.join(d['to'])}\nSubject: {d['subject']}\nAttachments: "
                        f"{', '.join(p.split(chr(92))[-1].split('/')[-1] for p in d['attachments']) or 'none'}\n\n"
                        f"{d['body']}")
            if not runner.settings.smtp_configured:
                st.caption("SMTP is not configured: an approved email is saved to the outbox (.eml), not delivered.")
        comment = st.text_input("Comment (optional, shared with the agent)", key=f"c{a['id']}")
        b1, b2, _ = st.columns([1, 1, 4])
        if b1.button("✅ Approve", key=f"ap{a['id']}", type="primary", use_container_width=True):
            try:
                runner.decide(a["id"], True, comment)
                st.toast("Approved — the workflow continues", icon="✅")
                st.rerun()
            except (ValueError, RuntimeError) as exc:
                st.error(str(exc))
        if b2.button("❌ Reject", key=f"rj{a['id']}", use_container_width=True):
            try:
                runner.decide(a["id"], False, comment)
                st.toast("Rejected — the agent will continue without it", icon="❌")
                st.rerun()
            except (ValueError, RuntimeError) as exc:
                st.error(str(exc))

st.markdown("#### Approval audit trail")
history = [a for a in repo.get_approvals() if a["status"] != "pending"]
if not history:
    st.caption("No decisions yet.")
else:
    st.dataframe(pd.DataFrame([{"Decided": a["decided_at"], "Workflow": a["objective_title"], "Subtask": a["task_key"],
                                "Tool": a["tool_name"], "Decision": a["status"], "By": a["decided_by"],
                                "Comment": a["comment"], "Action": a["reason"]} for a in history]),
                 hide_index=True, use_container_width=True)
