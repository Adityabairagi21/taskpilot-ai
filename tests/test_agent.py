"""The LangGraph workflow: planning, dynamic tool use, dependencies, retries, recovery, approval,
persistence, resumption, loop protection and the full demonstration (with a scripted LLM)."""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from database import repository as repo
from tests.conftest import calls, done, plan, say, tc
from tools.base import TransientToolError

TWO_STEP = plan(("T1", "Calculate budget", "Compute 3 laptops at 54999 INR plus 18% GST", []),
                ("T2", "Save the result", "Write the total into budget.md", ["T1"]))


def statuses(oid):
    return {t["task_key"]: t["status"] for t in repo.get_subtasks(oid)}


def tool_names(oid):
    return [c["tool_name"] for c in reversed(repo.get_tool_calls(oid))]


def test_multi_step_workflow_with_dynamic_tools(runner, llm, settings):
    llm.script = [
        TWO_STEP,
        calls(tc("calculator", expression="3 * 54999 * 1.18")),
        lambda msgs: calls(done("T1", f"Total is {json.loads(msgs[-1].content)['result']['result']} INR")),
        calls(tc("write_file", filename="budget.md", content="Total: 194696.46 INR")),
        calls(done("T2", "Saved budget.md")),
        say("## Summary\nBudget computed and saved."),
    ]
    oid = runner.start("Work out a laptop budget and save it", background=False)
    obj = repo.get_objective(oid)
    assert obj["status"] == "completed" and "Budget computed" in obj["final_summary"]
    assert statuses(oid) == {"T1": "completed", "T2": "completed"}
    assert tool_names(oid) == ["calculator", "update_task_status", "write_file", "update_task_status"]
    assert repo.get_subtasks(oid)[0]["result"] == "Total is 194696.46 INR"
    assert (settings.output_dir / "files" / "budget.md").read_text() == "Total: 194696.46 INR"
    # the second subtask was given the first one's result as context
    t2_context = next(m for m in llm.seen if any("YOUR CURRENT SUBTASK: T2" in str(x.content) for x in m))
    assert "Total is 194696.46 INR" in t2_context[1].content
    # every model call in execution had all tools available
    assert any(len(b) == 12 for b in llm.bound)


def test_history_and_record_are_persisted(runner, llm, settings):
    llm.script = [TWO_STEP, calls(done("T1", "Total is 1 INR")), calls(done("T2", "Saved nothing")), say("Done.")]
    oid = runner.start("Small workflow to check the history", background=False)
    kinds = [e["kind"] for e in repo.get_events(oid)]
    for k in ("start", "planning", "plan", "task_start", "decision", "task_done", "complete"):
        assert k in kinds
    roles = {m["role"] for m in repo.get_messages(oid)}
    assert {"planner", "assistant", "summary"} <= roles
    record = settings.output_dir / "reports" / f"workflow_{oid}.md"
    assert record.exists() and "T2 Save the result — completed" in record.read_text(encoding="utf-8")
    snap = runner.snapshot(oid)
    assert snap["next"] == [] and snap["values"]["outcome"] == "completed"


def test_invalid_plan_is_corrected(runner, llm):
    llm.script = [
        plan(("T1", "First", "Do the first thing please", ["T2"]), ("T2", "Second", "Do the second thing", [])),
        plan(("1", "First", "Do the first thing please", []), ("2", "Second", "Do the second thing", ["1"])),
        calls(done("T1")), calls(done("T2")), say("ok"),
    ]
    oid = runner.start("Objective that needs a corrected plan", background=False)
    assert repo.get_objective(oid)["status"] == "completed"
    assert any(e["error_type"] == "invalid_plan" for e in repo.get_errors(oid))
    assert repo.get_subtasks(oid)[1]["depends_on"] == ["T1"]


def test_plan_failure_after_max_attempts(runner, llm, settings):
    llm.script = [say("I will just do it.")] * settings.max_plan_attempts
    oid = runner.start("Objective where the model never plans", background=False)
    assert repo.get_objective(oid)["status"] == "failed"


def test_invalid_arguments_are_returned_to_model(runner, llm):
    llm.script = [
        TWO_STEP,
        calls(tc("calculator", expr="1+1")),                # wrong argument name
        lambda msgs: calls(tc("calculator", expression="1+1")) if "Extra inputs" in msgs[-1].content else say("?"),
        calls(done("T1", "Result is 2")),
        calls(tc("teleport", where="moon")),                # not an allowed tool
        calls(done("T2", "Nothing to save")),
        say("ok"),
    ]
    oid = runner.start("Check invalid arguments handling", background=False)
    errs = [e["error_type"] for e in repo.get_errors(oid)]
    assert errs.count("invalid_arguments") == 2
    calls_ = repo.get_tool_calls(oid)
    assert {c["status"] for c in calls_ if c["tool_name"] in ("calculator", "teleport")} == {"invalid", "success"}
    assert repo.get_objective(oid)["status"] == "completed"


def test_transient_tool_failure_is_retried(runner, llm, monkeypatch):
    attempts = {"n": 0}

    def flaky(ctx, args):
        attempts["n"] += 1
        if attempts["n"] < 3:
            raise TransientToolError("search backend timed out")
        return {"results": [{"title": "OpenAI", "url": "https://openai.com"}]}

    monkeypatch.setattr(runner.registry.get("web_search"), "func", flaky)
    llm.script = [TWO_STEP, calls(tc("web_search", query="ai companies")), calls(done("T1")), calls(done("T2")),
                  say("ok")]
    oid = runner.start("Search with a flaky backend", background=False)
    searches = [c for c in reversed(repo.get_tool_calls(oid)) if c["tool_name"] == "web_search"]
    assert [(c["attempt"], c["status"]) for c in searches] == [(1, "error"), (2, "error"), (3, "success")]
    assert [e["recovery_action"] for e in repo.get_errors(oid)] == ["automatic retry", "automatic retry"]
    assert any(e["kind"] == "retry" for e in repo.get_events(oid))


def test_retry_limit_then_model_tries_another_approach(runner, llm, monkeypatch, settings):
    def always_down(ctx, args):
        raise TransientToolError("down")

    monkeypatch.setattr(runner.registry.get("web_search"), "func", always_down)
    llm.script = [
        TWO_STEP,
        calls(tc("web_search", query="ai companies")),
        lambda msgs: calls(tc("calculator", expression="2+2")) if "failed after 3 attempts" in msgs[-1].content
        else say("unexpected"),
        calls(done("T1")), calls(done("T2")), say("ok"),
    ]
    oid = runner.start("Search when the backend is down", background=False)
    assert len([c for c in repo.get_tool_calls(oid) if c["tool_name"] == "web_search"]) == settings.max_tool_retries + 1
    assert repo.get_objective(oid)["status"] == "completed"


def test_failed_task_is_recovered_with_new_strategy(runner, llm):
    llm.script = [
        TWO_STEP,
        calls(tc("update_task_status", task_id="T1", status="failed", result="The source site was unavailable")),
        calls(tc("recovery_decision", action="retry", reason="Use the calculator directly",
                 revised_description="Compute 3*54999*1.18 with the calculator instead of searching")),
        calls(tc("calculator", expression="3*54999*1.18")), calls(done("T1", "194696.46")),
        calls(done("T2")), say("ok"),
    ]
    oid = runner.start("Workflow that needs recovery", background=False)
    t1 = repo.get_subtasks(oid)[0]
    assert t1["status"] == "completed" and t1["attempts"] == 1 and "instead of searching" in t1["description"]
    assert any(e["recovery_action"].startswith("retry") for e in repo.get_errors(oid))
    assert repo.get_objective(oid)["status"] == "completed"


def test_dependency_failure_skips_dependents_conditionally(runner, llm, settings):
    settings.max_task_recoveries = 0
    llm.script = [
        plan(("T1", "Fetch data", "Get the data needed", []), ("T2", "Use data", "Process the data", ["T1"]),
             ("T3", "Independent", "Something unrelated", [])),
        calls(tc("update_task_status", task_id="T1", status="failed", result="No data available anywhere")),
        calls(done("T3")), say("partial"),
    ]
    oid = runner.start("Workflow with a failing dependency", background=False)
    assert statuses(oid) == {"T1": "failed", "T2": "skipped", "T3": "completed"}
    assert repo.get_objective(oid)["status"] == "partial"


def test_recovery_abort_stops_workflow(runner, llm):
    llm.script = [TWO_STEP,
                  calls(tc("update_task_status", task_id="T1", status="failed", result="Impossible objective")),
                  calls(tc("recovery_decision", action="abort", reason="Cannot be done")), say("stopped")]
    oid = runner.start("Workflow that gets aborted", background=False)
    assert repo.get_objective(oid)["status"] == "failed"
    assert statuses(oid)["T2"] == "pending"


def test_loop_protection_per_task(runner, llm, settings):
    settings.max_task_recoveries = 0
    llm.script = [TWO_STEP] + [calls(tc("calculator", expression="1+1"))] * (settings.max_steps_per_task + 1)
    oid = runner.start("Agent that never finishes its task", background=False)
    t1 = repo.get_subtasks(oid)[0]
    assert t1["status"] == "failed" and "within" in t1["result"]
    assert any(e["error_type"] == "loop_guard" for e in repo.get_errors(oid))
    assert repo.get_objective(oid)["status"] == "failed"


def test_global_step_limit(runner, llm, settings):
    settings.max_total_steps = 3
    llm.script = [TWO_STEP, calls(done("T1")), calls(tc("calculator", expression="1")), calls(done("T2"))]
    oid = runner.start("Workflow hitting the global step limit", background=False)
    assert repo.get_objective(oid)["status"] == "failed"
    assert any("loop protection" in (e["message"] or "") or e["error_type"] == "loop_guard"
               for e in repo.get_errors(oid))


def test_text_only_answers_are_nudged_then_accepted(runner, llm):
    llm.script = [TWO_STEP, say("Thinking about it"), say("The total is 194,696.46 INR including GST."),
                  calls(done("T2")), say("ok")]
    oid = runner.start("Model that answers in prose", background=False)
    assert repo.get_subtasks(oid)[0]["result"].startswith("The total is")
    assert any("without calling a tool" in str(m.content) for msgs in llm.seen for m in msgs)


def test_wrong_task_id_is_corrected(runner, llm):
    llm.script = [TWO_STEP, calls(done("T2", "pretend")),
                  lambda msgs: calls(done("T1")) if "You are working on T1" in msgs[-1].content else say("?"),
                  calls(done("T2")), say("ok")]
    oid = runner.start("Model uses the wrong task id", background=False)
    assert repo.get_objective(oid)["status"] == "completed"


# --- human in the loop ----------------------------------------------------------------

EMAIL_PLAN = plan(("T1", "Draft email", "Draft the email to the reviewer", []),
                  ("T2", "Send email", "Send the drafted email", ["T1"]))


def _draft_then_send(llm):
    state = {}

    def send(msgs):
        draft_id = json.loads(msgs[-1].content)["result"]["draft_id"]
        state["draft"] = draft_id
        return calls(done("T1", f"Draft id {draft_id}"))

    llm.script = [
        EMAIL_PLAN,
        calls(tc("draft_email", to=["reviewer@example.com"], subject="Report", body="Please see the report.")),
        send,
        lambda msgs: calls(tc("send_email", draft_id=state["draft"])),
    ]
    return state


def test_approval_pauses_then_approve_executes(runner, llm, settings):
    state = _draft_then_send(llm)
    oid = runner.start("Draft and send an email", background=False)
    assert repo.get_objective(oid)["status"] == "awaiting_approval"
    pending = repo.get_approvals("pending")
    assert len(pending) == 1 and pending[0]["tool_name"] == "send_email"
    assert "reviewer@example.com" in pending[0]["reason"]
    assert runner.pending_interrupt(oid)["approval_id"] == pending[0]["id"]
    outbox = settings.output_dir / "emails" / "outbox" / f"{state['draft']}.eml"
    assert not outbox.exists()  # nothing sent before approval

    llm.script = [lambda msgs: calls(done("T2", "Email approved; saved to outbox")) if '"ok": true' in
                  msgs[-1].content else say("?"), say("All done")]
    runner.decide(pending[0]["id"], approved=True, comment="Looks good", background=False)
    assert outbox.exists()
    audit = repo.get_approvals(oid=oid)[0]
    assert audit["status"] == "approved" and audit["comment"] == "Looks good" and audit["decided_at"]
    assert repo.get_objective(oid)["status"] == "completed"


def test_rejection_blocks_action_and_workflow_continues(runner, llm, settings):
    state = _draft_then_send(llm)
    oid = runner.start("Draft and send an email", background=False)
    approval = repo.get_approvals("pending")[0]
    llm.script = [lambda msgs: calls(done("T2", "Sending was rejected by the human")) if "rejected_by_human" in
                  msgs[-1].content else say("?"), say("Finished without sending")]
    runner.decide(approval["id"], approved=False, comment="Not yet", background=False)
    assert not (settings.output_dir / "emails" / "outbox" / f"{state['draft']}.eml").exists()
    assert repo.get_approvals(oid=oid)[0]["status"] == "rejected"
    assert any(c["status"] == "rejected" for c in repo.get_tool_calls(oid))
    assert repo.get_objective(oid)["status"] == "completed"
    with pytest.raises(ValueError):
        runner.decide(approval["id"], approved=True)  # cannot decide twice


def test_agent_can_request_approval_itself(runner, llm):
    llm.script = [TWO_STEP, calls(tc("request_human_approval", action="Use a paid data source",
                                     details="Buy one report for 10 USD"))]
    oid = runner.start("Agent asks before an important step", background=False)
    approval = repo.get_approvals("pending")[0]
    assert approval["tool_name"] == "request_human_approval" and "paid data source" in approval["reason"]
    llm.script = [lambda msgs: calls(done("T1", "Approved")) if '"approved": true' in msgs[-1].content else say("?"),
                  calls(done("T2")), say("ok")]
    runner.decide(approval["id"], approved=True, background=False)
    assert repo.get_objective(oid)["status"] == "completed"


# --- persistence and resumption -------------------------------------------------------

def test_approval_survives_restart(settings, llm):
    from agent.runner import WorkflowRunner

    first = WorkflowRunner(settings, llm_factory=lambda _s: llm)
    _draft_then_send(llm)
    oid = first.start("Draft and send an email", background=False)
    approval_id = repo.get_approvals("pending")[0]["id"]
    del first  # "restart the app": a brand-new runner with a new checkpoint connection

    second = WorkflowRunner(settings, llm_factory=lambda _s: llm)
    assert second.pending_interrupt(oid)["approval_id"] == approval_id
    llm.script = [calls(done("T2", "Sent to outbox")), say("done")]
    second.decide(approval_id, approved=True, background=False)
    assert repo.get_objective(oid)["status"] == "completed"


def test_interrupted_workflow_resumes_from_checkpoint(settings, llm, monkeypatch):
    from agent.runner import WorkflowRunner

    first = WorkflowRunner(settings, llm_factory=lambda _s: llm)
    real = repo.get_artifacts
    count = {"n": 0}

    def crash_on_second_task(*a, **k):  # called when each subtask starts: crash as T2 starts
        count["n"] += 1
        if count["n"] == 2:
            raise RuntimeError("power cut")
        return real(*a, **k)

    llm.script = [TWO_STEP, calls(done("T1", "first part done"))]
    monkeypatch.setattr(repo, "get_artifacts", crash_on_second_task)
    oid = first.start("Workflow interrupted by a crash", background=False)
    assert repo.get_objective(oid)["status"] == "interrupted"
    assert statuses(oid)["T1"] == "completed"
    assert any(e["error_type"] == "crash" for e in repo.get_errors(oid))

    second = WorkflowRunner(settings, llm_factory=lambda _s: llm)
    llm.script = [calls(done("T2", "second part done")), say("resumed fine")]
    second.resume(oid, background=False)
    assert statuses(oid) == {"T1": "completed", "T2": "completed"}
    assert repo.get_objective(oid)["status"] == "completed"
    assert sum(1 for e in repo.get_events(oid) if e["kind"] == "plan") == 1  # did not re-plan


def test_stale_running_workflows_are_flagged_after_restart(settings, llm):
    from agent.runner import WorkflowRunner
    from database.db import execute

    oid = repo.create_objective("A workflow left running when the app closed", "ollama", "m")
    repo.set_objective_status(oid, "running")
    execute("UPDATE objectives SET updated_at=datetime('now','localtime','-1 hour') WHERE id=?", (oid,))
    WorkflowRunner(settings, llm_factory=lambda _s: llm)
    assert repo.get_objective(oid)["status"] == "interrupted"


def test_manual_retry_of_failed_subtasks(runner, llm, settings):
    settings.max_task_recoveries = 0
    llm.script = [TWO_STEP, calls(tc("update_task_status", task_id="T1", status="failed", result="Source was down")),
                  say("failed")]
    oid = runner.start("Workflow retried from the dashboard", background=False)
    assert repo.get_objective(oid)["status"] == "failed"
    llm.script = [calls(done("T1", "worked now")), calls(done("T2")), say("ok after retry")]
    runner.retry_failed(oid, background=False)
    assert statuses(oid) == {"T1": "completed", "T2": "completed"}
    assert repo.get_objective(oid)["status"] == "completed"


def test_llm_outage_fails_gracefully(runner, llm, settings):
    llm.script = [RuntimeError("connection refused")] * (settings.max_tool_retries + 1)
    oid = runner.start("Workflow when the model is offline", background=False)
    assert repo.get_objective(oid)["status"] == "failed"
    assert sum(e["error_type"] == "llm_error" for e in repo.get_errors(oid)) == settings.max_tool_retries + 1


def test_missing_api_key_is_reported(settings):
    from agent.runner import WorkflowRunner

    settings.llm_provider = "groq"
    settings.llm_api_key = ""
    import os

    os.environ.pop("GROQ_API_KEY", None)
    runner = WorkflowRunner(settings)
    oid = runner.start("Any objective without a key", background=False)
    obj = repo.get_objective(oid)
    assert obj["status"] == "failed" and "API key" in obj["final_summary"]


def test_start_validation(runner):
    with pytest.raises(ValueError):
        runner.start("hi")


# --- the complete demonstration ------------------------------------------------------

def test_end_to_end_ai_companies_demo(runner, llm, settings, monkeypatch):
    companies = ["OpenAI", "Anthropic", "Google DeepMind", "Mistral AI", "Cohere"]
    monkeypatch.setattr(runner.registry.get("web_search"), "func", lambda ctx, a: {
        "results": [{"title": c, "url": f"https://{c.split()[0].lower()}.example", "snippet": f"{c} is an AI company"}
                    for c in companies]})
    monkeypatch.setattr(runner.registry.get("fetch_webpage"), "func", lambda ctx, a: {
        "url": a.url, "title": a.url, "text": f"{a.url} offers LLM APIs, chat assistants and enterprise services."})
    state: dict = {}

    def remember_report(msgs):
        state["pdf"] = json.loads(msgs[-1].content)["result"]["pdf_path"]
        return calls(done("T4", f"Report saved at {state['pdf']}"))

    def draft(msgs):
        return calls(tc("draft_email", to=["demo.reviewer@example.com"], subject="AI companies report",
                        body="Hello, please find the comparison report attached.", attachments=[state["pdf"]]))

    def remember_draft(msgs):
        state["draft"] = json.loads(msgs[-1].content)["result"]["draft_id"]
        return calls(done("T5", f"Draft {state['draft']} ready"))

    llm.script = [
        plan(("T1", "Find companies", "Search the web for five AI companies", []),
             ("T2", "Collect information", "Fetch each company's site and note services", ["T1"]),
             ("T3", "Compare", "Summarise and compare the five companies", ["T2"]),
             ("T4", "Write report", "Generate and save a professional PDF report", ["T3"]),
             ("T5", "Draft email", "Draft an email sharing the report", ["T4"]),
             ("T6", "Send email", "Send the email (needs approval)", ["T5"])),
        calls(tc("web_search", query="leading AI companies")), calls(done("T1", ", ".join(companies))),
        calls(*[tc("fetch_webpage", url=f"https://{c.split()[0].lower()}.example") for c in companies]),
        calls(done("T2", "All five offer LLM APIs and enterprise services")),
        calls(tc("summarize_text", text="OpenAI, Anthropic, Google DeepMind, Mistral AI and Cohere all offer LLM APIs "
                 "and enterprise services with different focuses.", focus="services")),
        say("All five sell LLM APIs; they differ in openness and enterprise focus."),  # the summarizer's own call
        calls(done("T3", "Comparison ready")),
        calls(tc("generate_report", title="AI Companies Comparison",
                 executive_summary="Five leading AI companies compared by services and focus.",
                 sections=[{"heading": c, "content": f"{c} offers LLM APIs."} for c in companies],
                 comparison_table={"title": "Comparison", "columns": ["Company", "Main services"],
                                   "rows": [[c, "LLM APIs"] for c in companies]},
                 sources=[f"https://{c.split()[0].lower()}.example" for c in companies])),
        remember_report, draft, remember_draft,
        lambda msgs: calls(tc("send_email", draft_id=state["draft"])),
    ]
    oid = runner.start("Research five AI companies, compare them, generate a report, save it and prepare an email "
                       "to share it", background=False)
    assert repo.get_objective(oid)["status"] == "awaiting_approval"
    assert statuses(oid) == {"T1": "completed", "T2": "completed", "T3": "completed", "T4": "completed",
                             "T5": "completed", "T6": "running"}
    assert Path(state["pdf"]).read_bytes()[:4] == b"%PDF"
    assert tool_names(oid).count("fetch_webpage") == 5

    llm.script = [calls(done("T6", "Email approved and queued")), say("## Done\nReport created and shared.")]
    runner.decide(repo.get_approvals("pending")[0]["id"], approved=True, background=False)
    obj = repo.get_objective(oid)
    assert obj["status"] == "completed" and "Report created" in obj["final_summary"]
    kinds = {a["kind"] for a in repo.get_artifacts(oid)}
    assert {"report_pdf", "report_md", "email_draft", "email_outbox", "workflow_record"} <= kinds


def test_long_or_truncated_prose_answer_is_accepted_without_nudging(runner, llm):
    from langchain_core.messages import AIMessage

    long_answer = "Findings: " + "OpenAI sells GPT models and an API. " * 30
    cut = AIMessage(content="Partial comparison of the companies " * 5, response_metadata={"finish_reason": "length"})
    llm.script = [TWO_STEP, say(long_answer), cut, say("ok")]
    oid = runner.start("Model that writes a long answer", background=False)
    tasks = repo.get_subtasks(oid)
    assert tasks[0]["result"].startswith("Findings:") and tasks[1]["result"].endswith("token limit]")
    assert not any("without calling a tool" in str(m.content) for msgs in llm.seen for m in msgs)


def test_at_recovery_limit_model_can_skip_and_dependents_still_run(runner, llm, settings):
    settings.max_task_recoveries = 0
    llm.script = [
        TWO_STEP,
        calls(tc("update_task_status", task_id="T1", status="failed", result="Could not structure the data")),
        lambda msgs: calls(tc("recovery_decision", action="retry", reason="try again"))
        if "retry limit for this subtask is reached" in msgs[0].content else say("?"),
        calls(done("T2", "Saved with the data available")), say("partial result"),
    ]
    oid = runner.start("Workflow continuing after a skipped step", background=False)
    assert statuses(oid) == {"T1": "skipped", "T2": "completed"}
    assert repo.get_objective(oid)["status"] == "partial"
    assert any("Retry limit reached" in (e["recovery_action"] or "") for e in repo.get_errors(oid))


def test_unassessable_approval_check_becomes_a_tool_error_not_a_crash(runner, llm):
    llm.script = [TWO_STEP,
                  calls(tc("write_file", filename="report.pdf", content="x", overwrite=True)),
                  lambda msgs: calls(done("T1", "Saved as markdown instead")) if "not allowed" in msgs[-1].content
                  else say("?"),
                  calls(done("T2")), say("ok")]
    oid = runner.start("Save a file with a bad extension", background=False)
    assert repo.get_objective(oid)["status"] == "completed"
    assert not any(e["error_type"] == "crash" for e in repo.get_errors(oid))


def test_retry_clears_the_previous_summary(runner, llm, settings):
    settings.max_task_recoveries = 0
    llm.script = [TWO_STEP, calls(tc("update_task_status", task_id="T1", status="failed", result="Source was down")),
                  say("no decision"), say("old summary of the failed run")]
    oid = runner.start("Workflow whose summary must be replaced", background=False)
    assert "old summary" in repo.get_objective(oid)["final_summary"]
    llm.script = [calls(done("T1")), calls(done("T2")), say("new summary after retry")]
    runner.retry_failed(oid, background=False)
    assert repo.get_objective(oid)["final_summary"] == "new summary after retry"
