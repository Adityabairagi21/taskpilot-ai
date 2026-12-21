"""Shared UI pieces: the runner singleton, styling, status badges and small render helpers."""
from __future__ import annotations

import html
import json
from pathlib import Path

import streamlit as st

from agent.runner import WorkflowRunner
from database import repository as repo

STATUS_STYLE = {
    # status: (label, css class, icon)
    "planning": ("Planning", "info", "◔"),
    "running": ("Running", "info", "▶"),
    "awaiting_approval": ("Awaiting approval", "warn", "⏸"),
    "interrupted": ("Interrupted", "warn", "⚠"),
    "completed": ("Completed", "good", "✔"),
    "partial": ("Partly completed", "warn", "◐"),
    "failed": ("Failed", "bad", "✘"),
    "cancelled": ("Cancelled", "muted", "■"),
    "pending": ("Pending", "muted", "·"),
    "skipped": ("Skipped", "muted", "↷"),
    "success": ("Success", "good", "✔"),
    "error": ("Error", "bad", "✘"),
    "invalid": ("Invalid args", "bad", "✘"),
    "rejected": ("Rejected", "bad", "✘"),
    "approved": ("Approved", "good", "✔"),
}

EVENT_ICON = {"start": "🚀", "planning": "🧭", "plan": "🗺️", "task_start": "▶️", "decision": "🧠", "tool": "🛠️",
              "retry": "🔁", "error": "⚠️", "recovery": "🩹", "approval": "✋", "task_done": "✅",
              "task_failed": "❌", "skip": "↷", "complete": "🏁", "resume": "⏯️", "cancel": "⏹️"}

DEMO_OBJECTIVE = ("Research five AI companies, collect their services and important information, compare them, "
                  "generate a professional report, save it, and prepare an email to demo.reviewer@example.com "
                  "to share the report.")


@st.cache_resource
def get_runner() -> WorkflowRunner:
    return WorkflowRunner()


def load_css() -> None:
    css = (Path(__file__).parent / "theme.css").read_text(encoding="utf-8")
    st.markdown(f"<style>{css}</style>", unsafe_allow_html=True)


def esc(text) -> str:
    return html.escape(str(text if text is not None else ""))


def badge(status: str) -> str:
    label, cls, icon = STATUS_STYLE.get(status, (status, "muted", "·"))
    return f'<span class="tp-badge tp-{cls}">{icon} {esc(label)}</span>'


def page_header(title: str, subtitle: str = "") -> None:
    st.markdown(f'<div class="tp-header"><h1>{esc(title)}</h1><p>{esc(subtitle)}</p></div>', unsafe_allow_html=True)


def kpi(label: str, value, sub: str = "") -> str:
    return (f'<div class="tp-kpi"><div class="tp-kpi-label">{esc(label)}</div>'
            f'<div class="tp-kpi-value">{esc(value)}</div><div class="tp-kpi-sub">{esc(sub)}</div></div>')


def kpi_row(items: list[tuple[str, object, str]]) -> None:
    st.markdown('<div class="tp-kpis">' + "".join(kpi(*i) for i in items) + "</div>", unsafe_allow_html=True)


def workflow_picker(key: str, label: str = "Workflow", default: str | None = None) -> str | None:
    objs = repo.list_objectives()
    if not objs:
        st.info("No workflows yet. Start one in the Agent Workspace.")
        return None
    ids = [o["id"] for o in objs]
    labels = {o["id"]: f"{STATUS_STYLE.get(o['status'], (o['status'],))[0]} · {o['title']}  ({o['created_at'][5:16]})"
              for o in objs}
    preferred = default or st.session_state.get("selected_workflow")
    index = ids.index(preferred) if preferred in ids else 0
    choice = st.selectbox(label, ids, index=index, format_func=lambda i: labels[i], key=key)
    st.session_state["selected_workflow"] = choice
    return choice


def render_plan(oid: str) -> None:
    tasks = repo.get_subtasks(oid)
    if not tasks:
        st.caption("The plan appears here once the planner has finished.")
        return
    rows = []
    for t in tasks:
        deps = ", ".join(t["depends_on"]) or "—"
        tools = ", ".join(t["suggested_tools"]) or "—"
        result = esc((t["result"] or "")[:420]) + ("…" if t["result"] and len(t["result"]) > 420 else "")
        retry = f'<span class="tp-chip">recovery ×{t["attempts"]}</span>' if t["attempts"] else ""
        rows.append(
            f'<div class="tp-task tp-task-{esc(t["status"])}"><div class="tp-task-head"><span class="tp-task-id">'
            f'{esc(t["task_key"])}</span><span class="tp-task-title">{esc(t["title"])}</span>{retry}'
            f'{badge(t["status"])}</div><div class="tp-task-desc">{esc(t["description"])}</div>'
            f'<div class="tp-task-meta">depends on: <b>{esc(deps)}</b> · suggested tools: {esc(tools)} · '
            f'steps: {t["steps"]}</div>' + (f'<div class="tp-task-result">{result}</div>' if result else "") + "</div>")
    st.markdown("".join(rows), unsafe_allow_html=True)


def render_timeline(oid: str, limit: int = 80) -> None:
    events = repo.get_events(oid)[-limit:]
    if not events:
        st.caption("No events yet.")
        return
    items = []
    for e in reversed(events):
        icon = EVENT_ICON.get(e["kind"], "•")
        task = f'<span class="tp-chip">{esc(e["task_key"])}</span>' if e["task_key"] else ""
        items.append(f'<div class="tp-event tp-ev-{esc(e["kind"])}"><span class="tp-ev-icon">{icon}</span>'
                     f'<span class="tp-ev-time">{esc(e["created_at"][11:19])}</span>{task}'
                     f'<span class="tp-ev-msg">{esc(e["message"])}</span></div>')
    st.markdown('<div class="tp-timeline">' + "".join(items) + "</div>", unsafe_allow_html=True)


def render_tool_log(oid: str | None, limit: int = 200) -> None:
    calls = repo.get_tool_calls(oid, limit)
    if not calls:
        st.caption("No tool calls yet.")
        return
    for c in calls:
        args = json.loads(c["arguments"]) if c["arguments"] else {}
        title = (f'{STATUS_STYLE.get(c["status"], ("",))[0]} · {c["task_key"] or "—"} · {c["tool_name"]} · '
                 f'attempt {c["attempt"]} · {c["duration_ms"]} ms · {c["created_at"][11:19]}')
        with st.expander(title, expanded=False):
            st.markdown("**Arguments chosen by the agent**")
            st.json(args, expanded=True)
            if c["error"]:
                st.error(c["error"])
            if c["output"]:
                st.markdown("**Output**")
                try:
                    st.json(json.loads(c["output"]), expanded=False)
                except (ValueError, TypeError):
                    st.code(c["output"][:4000])
