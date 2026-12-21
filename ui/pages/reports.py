"""Final reports, saved files and email drafts, with downloads."""
import json
from pathlib import Path

import streamlit as st

from database import repository as repo
from ui.common import page_header

page_header("Reports & Files", "Everything the agent produced: PDF/Markdown reports, files, email drafts and "
                               "workflow records.")

KIND_LABEL = {"report_pdf": "📄 PDF report", "report_md": "📝 Markdown report", "file": "📁 File",
              "email_draft": "✉️ Email draft", "email_sent": "📨 Email sent", "email_outbox": "📤 Approved email (outbox)",
              "workflow_record": "🧾 Workflow record"}
MIME = {".pdf": "application/pdf", ".md": "text/markdown", ".json": "application/json", ".eml": "message/rfc822",
        ".csv": "text/csv", ".txt": "text/plain", ".html": "text/html"}

artifacts = repo.get_artifacts()
if not artifacts:
    st.info("No files yet. Run a workflow from the Agent Workspace.")
    st.stop()

kinds = sorted({a["kind"] for a in artifacts})
chosen = st.multiselect("Show", kinds, default=kinds, format_func=lambda k: KIND_LABEL.get(k, k))
for a in [x for x in artifacts if x["kind"] in chosen]:
    path = Path(a["path"])
    with st.container(border=True):
        c1, c2 = st.columns([5, 1])
        c1.markdown(f"**{KIND_LABEL.get(a['kind'], a['kind'])} · {a['title']}**  \n"
                    f"<small>{a['objective_title']} · {a['created_at']} · `{path.name}`</small>", unsafe_allow_html=True)
        if path.exists():
            c2.download_button("Download", path.read_bytes(), file_name=path.name,
                               mime=MIME.get(path.suffix.lower(), "application/octet-stream"),
                               key=f"dl{a['id']}", use_container_width=True)
            if path.suffix.lower() == ".md":
                with st.expander("Preview"):
                    st.markdown(path.read_text(encoding="utf-8"))
            elif a["kind"] == "email_draft":
                with st.expander("Preview"):
                    d = json.loads(path.read_text(encoding="utf-8"))
                    st.text(f"To: {', '.join(d['to'])}\nSubject: {d['subject']}\nStatus: {d.get('status')}\n\n{d['body']}")
        else:
            c2.caption("file missing")
