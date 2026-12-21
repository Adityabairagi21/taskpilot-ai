"""Provider configuration (read from .env), connection test, limits and the tool catalogue."""
import streamlit as st

from agent.llm import check_connection
from config import PROVIDER_BASE_URLS
from ui.common import get_runner, page_header

runner = get_runner()
s = runner.settings
page_header("Settings", "The LLM provider and limits come from the .env file (see .env.example).")

c1, c2 = st.columns(2)
with c1, st.container(border=True):
    st.markdown("#### Language model")
    st.markdown(f"- **Provider:** `{s.llm_provider}` (supported: {', '.join(PROVIDER_BASE_URLS)} or a custom "
                f"`LLM_BASE_URL`)\n- **Model:** `{s.resolved_model}`\n- **Endpoint:** `{s.resolved_base_url}`\n"
                f"- **API key:** {'set' if s.resolved_api_key and s.llm_provider != 'ollama' else 'not needed (local)' if s.llm_provider == 'ollama' else '**missing**'}")
    if st.button("Test connection", type="primary"):
        with st.spinner("Calling the model…"):
            ok, msg = check_connection(s)
        (st.success if ok else st.error)(msg)
with c2, st.container(border=True):
    st.markdown("#### Agent limits (loop protection & recovery)")
    st.markdown(f"- Max total steps per workflow: **{s.max_total_steps}**\n- Max steps per subtask: "
                f"**{s.max_steps_per_task}**\n- Automatic tool retries: **{s.max_tool_retries}**\n- Recovery attempts "
                f"per subtask: **{s.max_task_recoveries}**\n- Planning attempts: **{s.max_plan_attempts}**\n"
                f"- Web search: **{'Tavily' if s.tavily_api_key else 'keyless (ddgs: Bing/Yahoo/Google)'}**\n"
                f"- Email delivery: **{'SMTP ' + s.smtp_host if s.smtp_configured else 'outbox only (SMTP not set)'}**")

st.markdown("#### Tools the agent can call")
for spec in runner.registry.specs.values():
    flags = []
    if spec.approval_reason or spec.name == "request_human_approval":
        flags.append("needs approval" if spec.name != "write_file" else "approval when overwriting")
    if spec.control:
        flags.append("workflow control")
    with st.expander(f"`{spec.name}` · {spec.category}" + (f" · {' · '.join(flags)}" if flags else "")):
        st.write(spec.description)
        st.json(spec.args_model.model_json_schema(), expanded=False)
st.caption(f"Data folder: {s.data_dir}")
