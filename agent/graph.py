"""The TaskPilot LangGraph workflow.

    START → planner → scheduler → executor ⇄ tools ⇄ approval (interrupt)
                          ↑           │         │
                          │           └── recovery (task failed)
                          └───────────────────────┘
                      scheduler → finalizer → END   (no runnable tasks left)

* planner    – the LLM writes a structured plan (subtasks + dependencies) through the submit_plan tool.
* scheduler  – picks the next subtask whose dependencies are done; skips subtasks whose dependency failed.
* executor   – the LLM, with every tool bound, decides the next action for the current subtask.
* tools      – validates arguments, runs allowlisted tools with automatic retries, logs everything.
* approval   – pauses the graph with interrupt() until a human approves or rejects a sensitive call.
* recovery   – the LLM chooses retry-with-new-strategy / skip / abort for a failed subtask.
* finalizer  – the LLM writes the execution summary; the workflow record is saved.
"""
from __future__ import annotations

import copy
import json
import logging
import re
import time
from datetime import date
from typing import Any

from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage
from langgraph.graph import END, START, StateGraph
from langgraph.types import interrupt
from pydantic import ValidationError

from agent import prompts
from agent.state import AgentState, Plan, RecoveryDecision, plan_tool_schema, recovery_tool_schema
from config import Settings
from database import repository as repo
from tools.base import ArgumentError, ToolContext, ToolError, ToolRegistry, ToolSpec, TransientToolError

log = logging.getLogger(__name__)


class LLMUnavailable(Exception):
    pass


class TaskPilotGraph:
    def __init__(self, llm, registry: ToolRegistry, settings: Settings, checkpointer=None):
        self.llm = llm
        self.registry = registry
        self.settings = settings
        self.graph = self._build().compile(checkpointer=checkpointer)

    # ------------------------------------------------------------------ helpers

    @staticmethod
    def _find(plan: list[dict], key: str | None) -> dict | None:
        return next((t for t in plan if t["id"] == key), None)

    def _ctx(self, state: AgentState) -> ToolContext:
        return ToolContext(state["objective_id"], state.get("current_task"), self.settings, self.llm)

    def _invoke(self, runnable, messages: list, oid: str, task_key: str | None, what: str):
        """Call the model with retries for transient provider errors."""
        last: Exception | None = None
        for attempt in range(1, self.settings.max_tool_retries + 2):
            try:
                return runnable.invoke(messages)
            except Exception as exc:  # noqa: BLE001 - provider SDKs raise many types
                last = exc
                more = attempt <= self.settings.max_tool_retries
                repo.log_error(oid, task_key, None, "llm_error", f"{what}: {type(exc).__name__}: {str(exc)[:300]}",
                               attempt, "automatic retry" if more else "none")
                if more:
                    repo.log_event(oid, "retry", f"Language model call failed ({type(exc).__name__}); retrying",
                                   task_key)
                    time.sleep(self.settings.retry_backoff_seconds * attempt)
        raise LLMUnavailable(f"{type(last).__name__}: {str(last)[:200]}")

    @staticmethod
    def _compact(messages: list) -> list:
        """Keep the context small: shorten old tool outputs, keep the last four in full."""
        tool_idx = [i for i, m in enumerate(messages) if isinstance(m, ToolMessage)]
        old = set(tool_idx[:-4])
        out = []
        for i, m in enumerate(messages):
            if i in old and len(str(m.content)) > 700:
                m = ToolMessage(content=str(m.content)[:700] + " …[older output shortened]",
                                tool_call_id=m.tool_call_id, name=m.name)
            out.append(m)
        return out

    def _tool_message(self, call: dict, payload: dict) -> ToolMessage:
        text = json.dumps(payload, ensure_ascii=False, default=str)
        limit = self.settings.max_tool_output_chars
        if len(text) > limit:
            text = text[:limit] + " …[truncated]"
        return ToolMessage(content=text, tool_call_id=call["id"], name=call["name"])

    def _execute(self, spec: ToolSpec, args, call: dict, ctx: ToolContext) -> ToolMessage:
        """Run one validated tool call: automatic retries for transient errors, full logging."""
        oid, task = ctx.objective_id, ctx.task_key
        arg_dict = args.model_dump(mode="json")
        retries = self.settings.max_tool_retries
        for attempt in range(1, retries + 2):
            started = time.perf_counter()
            try:
                result = spec.func(ctx, args)
                ms = int((time.perf_counter() - started) * 1000)
                output = json.dumps(result, ensure_ascii=False, default=str)
                repo.log_tool_call(oid, task, call["id"], spec.name, arg_dict, status="success", output=output[:20000],
                                   attempt=attempt, duration_ms=ms)
                repo.log_event(oid, "tool", f"{spec.name} succeeded ({ms} ms)", task,
                               {"tool": spec.name, "args": arg_dict})
                return self._tool_message(call, {"ok": True, "result": result})
            except TransientToolError as exc:
                ms = int((time.perf_counter() - started) * 1000)
                more = attempt <= retries
                repo.log_tool_call(oid, task, call["id"], spec.name, arg_dict, status="error", error=str(exc),
                                   attempt=attempt, duration_ms=ms)
                repo.log_error(oid, task, spec.name, "transient", str(exc), attempt,
                               "automatic retry" if more else "returned to model for another strategy")
                if more:
                    repo.log_event(oid, "retry", f"{spec.name} failed ({exc}); retry {attempt}/{retries}", task)
                    time.sleep(self.settings.retry_backoff_seconds * attempt)
                    continue
                return self._tool_message(call, {"ok": False, "error": f"{exc} (failed after {attempt} attempts)",
                                                 "hint": "Use a different approach or source."})
            except ToolError as exc:
                error, kind = str(exc), "tool_error"
            except Exception as exc:  # noqa: BLE001 - a tool bug must not kill the workflow
                log.exception("Tool %s crashed", spec.name)
                error, kind = f"Unexpected {type(exc).__name__} in {spec.name}.", "unexpected"
            ms = int((time.perf_counter() - started) * 1000)
            repo.log_tool_call(oid, task, call["id"], spec.name, arg_dict, status="error", error=error,
                               attempt=attempt, duration_ms=ms)
            repo.log_error(oid, task, spec.name, kind, error, attempt, "returned to model for another strategy")
            repo.log_event(oid, "error", f"{spec.name} failed: {error}", task)
            return self._tool_message(call, {"ok": False, "error": error,
                                             "hint": "Fix the arguments or try a different approach."})
        raise AssertionError("unreachable")

    def _set_task(self, oid: str, task: dict, status: str, result: str | None = None) -> None:
        task["status"] = status
        if result is not None:
            task["result"] = result
        repo.sync_task(oid, task)

    # ------------------------------------------------------------------ nodes

    def planner(self, state: AgentState) -> dict:
        oid, objective = state["objective_id"], state["objective"]
        repo.set_objective_status(oid, "planning")
        repo.log_event(oid, "planning", "Understanding the objective and creating an execution plan")
        tool_names = ", ".join(n for n, s in self.registry.specs.items() if not s.control)
        messages: list = [SystemMessage(content=prompts.PLANNER_PROMPT.format(tools=tool_names)),
                          HumanMessage(content=f"Objective: {objective}")]
        model = self.llm.bind_tools([plan_tool_schema()])
        steps = state.get("total_steps", 0)
        last_error = "no attempt"
        for attempt in range(1, self.settings.max_plan_attempts + 1):
            steps += 1
            try:
                ai = self._invoke(model, messages, oid, None, "planning")
            except LLMUnavailable as exc:
                return {"outcome": "failed", "failure_reason": f"The language model is unavailable: {exc}",
                        "total_steps": steps}
            raw, call = self._plan_payload(ai)
            try:
                plan = Plan.model_validate(_normalise_plan(raw))
            except (ValidationError, ValueError, TypeError) as exc:
                last_error = str(exc).split("\n", 1)[-1][:500] if isinstance(exc, ValidationError) else str(exc)
                repo.log_error(oid, None, "submit_plan", "invalid_plan", last_error, attempt,
                               "asked the model to fix the plan")
                repo.log_event(oid, "error", f"Plan attempt {attempt} was invalid; asking the model to fix it")
                messages.append(ai)
                feedback = f"The plan was invalid: {last_error}. Call submit_plan again with a corrected plan."
                messages.append(ToolMessage(content=feedback, tool_call_id=call["id"], name="submit_plan")
                                if call else HumanMessage(content=feedback))
                continue
            tasks = []
            for t in plan.tasks:
                tasks.append({"id": t.id, "title": t.title, "description": t.description, "depends_on": t.depends_on,
                              "suggested_tools": [x for x in t.suggested_tools if self.registry.get(x)],
                              "status": "pending", "result": None, "attempts": 0, "steps": 0})
            repo.save_plan(oid, tasks)
            repo.set_objective_status(oid, "running")
            repo.log_message(oid, None, "planner", json.dumps({"tasks": tasks}, indent=1)[:8000])
            repo.log_event(oid, "plan", f"Plan created with {len(tasks)} subtasks", None,
                           [{"id": t["id"], "title": t["title"], "depends_on": t["depends_on"]} for t in tasks])
            return {"plan": tasks, "total_steps": steps, "plan_attempts": attempt}
        return {"outcome": "failed", "failure_reason": f"Could not create a valid plan: {last_error}",
                "total_steps": steps, "plan_attempts": self.settings.max_plan_attempts}

    @staticmethod
    def _plan_payload(ai: AIMessage) -> tuple[Any, dict | None]:
        for call in ai.tool_calls or []:
            if call["name"] == "submit_plan":
                return call["args"], call
        # Some local models write the JSON as text instead of a tool call: accept it if it parses.
        text = ai.content if isinstance(ai.content, str) else ""
        match = re.search(r"\{.*\}", text, re.S)
        if match:
            try:
                return json.loads(match.group(0)), None
            except json.JSONDecodeError:
                pass
        raise_text = text[:200] or "(empty)"
        return {"_error": f"no submit_plan call; model said: {raise_text}"}, None

    def scheduler(self, state: AgentState) -> dict:
        oid = state["objective_id"]
        plan = copy.deepcopy(state.get("plan") or [])
        if state.get("total_steps", 0) >= self.settings.max_total_steps:
            repo.log_error(oid, None, None, "loop_guard", "The global step limit was reached.", 1, "workflow stopped")
            return {"outcome": "failed", "failure_reason": f"Stopped after {self.settings.max_total_steps} steps "
                    "(loop protection).", "current_task": None}
        status = {t["id"]: t["status"] for t in plan}
        changed = True
        while changed:  # conditional execution: a failed dependency skips everything that needs it
            changed = False
            for t in plan:
                if t["status"] == "pending":
                    failed = [d for d in t["depends_on"] if status.get(d) == "failed"]
                    if failed:
                        self._set_task(oid, t, "skipped", f"Skipped because dependency {', '.join(failed)} failed.")
                        status[t["id"]] = "failed"  # propagate to tasks depending on this one
                        repo.log_event(oid, "skip", f"{t['id']} skipped: dependency {', '.join(failed)} failed",
                                       t["id"])
                        changed = True
        ready = [t for t in plan if t["status"] == "pending"
                 and all(status.get(d) in ("completed", "skipped") for d in t["depends_on"])]
        if not ready:
            done = [t for t in plan if t["status"] == "completed"]
            failed = [t for t in plan if t["status"] in ("failed",)]
            skipped = [t for t in plan if t["status"] == "skipped"]
            outcome = "completed" if done and not failed and not skipped else ("partial" if done else "failed")
            return {"plan": plan, "current_task": None, "outcome": outcome,
                    "failure_reason": None if outcome == "completed" else
                    f"{len(failed)} failed, {len(skipped)} skipped subtasks."}
        task = ready[0]
        self._set_task(oid, task, "running")
        repo.log_event(oid, "task_start", f"Started {task['id']}: {task['title']}", task["id"])
        return {"plan": plan, "current_task": task["id"], "call_queue": [], "nudges": 0,
                "messages": self._task_messages(state, plan, task)}

    def _task_messages(self, state: AgentState, plan: list[dict], task: dict) -> list:
        icons = {"completed": "✔", "failed": "✘", "skipped": "↷", "running": "▶", "pending": "·"}
        plan_text = "\n".join(f"{icons.get(t['status'], '·')} {t['id']} {t['title']}"
                              + (f" (needs {', '.join(t['depends_on'])})" if t["depends_on"] else "") for t in plan)
        finished = [t for t in plan if t["status"] in ("completed", "skipped") and t.get("result")]
        budget = max(600, 6000 // max(1, len(finished)))
        results = "\n\n".join(f"[{t['id']} {t['title']} – {t['status']}]\n{t['result'][:budget]}" for t in finished)
        artifacts = repo.get_artifacts(state["objective_id"])
        files = "\n".join(f"- {a['kind']}: {a['path']}" for a in artifacts) or "(none)"
        hint = (f"Suggested tools: {', '.join(task['suggested_tools'])}." if task["suggested_tools"] else "")
        if task["attempts"]:
            hint += f"\nThis is recovery attempt {task['attempts']}: the previous approach failed. Use a different one."
        context = prompts.TASK_CONTEXT.format(objective=state["objective"], plan=plan_text,
                                              results=results or "(none yet)", artifacts=files, task_id=task["id"],
                                              title=task["title"], description=task["description"], hint=hint)
        return [SystemMessage(content=prompts.EXECUTOR_PROMPT.format(today=date.today().isoformat())),
                HumanMessage(content=context)]

    def executor(self, state: AgentState) -> dict:
        oid = state["objective_id"]
        plan = copy.deepcopy(state["plan"])
        task = self._find(plan, state["current_task"])
        steps = state.get("total_steps", 0) + 1
        task["steps"] = task.get("steps", 0) + 1
        repo.bump_steps(oid, steps)
        if task["steps"] > self.settings.max_steps_per_task:
            self._set_task(oid, task, "failed", f"Did not finish within {self.settings.max_steps_per_task} steps.")
            repo.log_error(oid, task["id"], None, "loop_guard", task["result"], task["steps"], "sent to recovery")
            return {"plan": plan, "total_steps": steps}
        model = self.llm.bind_tools(self.registry.schemas())
        try:
            ai = self._invoke(model, self._compact(state["messages"]), oid, task["id"], "executor")
        except LLMUnavailable as exc:
            self._set_task(oid, task, "failed", f"Language model unavailable: {exc}")
            return {"plan": plan, "total_steps": steps}
        messages = list(state["messages"]) + [ai]
        text = ai.content.strip() if isinstance(ai.content, str) else ""
        if ai.tool_calls:
            names = ", ".join(c["name"] for c in ai.tool_calls)
            repo.log_message(oid, task["id"], "assistant", text or f"→ {names}")
            repo.log_event(oid, "decision", f"Agent chose: {names}", task["id"],
                           [{"tool": c["name"], "args": c["args"]} for c in ai.tool_calls])
            repo.sync_task(oid, task)
            return {"plan": plan, "messages": messages, "total_steps": steps, "nudges": 0,
                    "call_queue": [{"id": c["id"], "name": c["name"], "args": c["args"]} for c in ai.tool_calls]}
        repo.log_message(oid, task["id"], "assistant", text or "(empty reply)")
        truncated = (ai.response_metadata or {}).get("finish_reason") == "length"
        if (state.get("nudges", 0) >= 1 and len(text) > 20) or len(text) > 600 or truncated:
            # The model answered the subtask in prose (or a second time after a nudge): its answer is the result.
            # Nudging a long answer again would only make the model repeat it.
            self._set_task(oid, task, "completed", text[:4000] + (" …[answer cut at the token limit]" if truncated else ""))
            repo.log_event(oid, "task_done", f"{task['id']} completed (model answered directly)", task["id"])
            return {"plan": plan, "messages": messages, "total_steps": steps}
        repo.sync_task(oid, task)
        messages.append(HumanMessage(content=prompts.NUDGE.format(task_id=task["id"])))
        return {"plan": plan, "messages": messages, "total_steps": steps, "nudges": state.get("nudges", 0) + 1,
                "call_queue": []}

    def tools(self, state: AgentState) -> dict:
        oid = state["objective_id"]
        plan = copy.deepcopy(state["plan"])
        task = self._find(plan, state["current_task"])
        queue = list(state.get("call_queue") or [])
        messages = list(state["messages"])
        ctx = self._ctx(state)
        while queue:
            call = queue[0]
            spec = self.registry.get(call["name"])
            try:
                args = self.registry.validate(call["name"], call["args"])
            except ArgumentError as exc:
                repo.log_tool_call(oid, task["id"], call["id"], call["name"], call["args"] or {}, status="invalid",
                                   error=str(exc))
                repo.log_error(oid, task["id"], call["name"], "invalid_arguments", str(exc), 1,
                               "returned to model for correction")
                repo.log_event(oid, "error", f"Rejected invalid call to {call['name']}", task["id"])
                messages.append(self._tool_message(call, {"ok": False, "error": str(exc),
                                                          "hint": "Correct the arguments to match the schema."}))
                queue.pop(0)
                continue
            if spec.name == "update_task_status":
                if args.task_id != task["id"]:
                    messages.append(self._tool_message(call, {"ok": False, "error": f"You are working on {task['id']}"
                                                          f", not {args.task_id}. Use task_id '{task['id']}'."}))
                else:
                    self._set_task(oid, task, args.status, args.result)
                    repo.log_tool_call(oid, task["id"], call["id"], spec.name, args.model_dump(), status="success",
                                       output=args.status)
                    repo.log_event(oid, "task_done" if args.status == "completed" else "task_failed",
                                   f"{task['id']} {args.status}: {args.result[:160]}", task["id"])
                    messages.append(self._tool_message(call, {"ok": True, "task": task["id"], "status": args.status}))
                queue.pop(0)
                continue
            try:
                needs_approval = spec.name == "request_human_approval" or bool(
                    spec.approval_reason is not None and spec.approval_reason(ctx, args))
            except Exception:  # noqa: BLE001 - a call the check cannot even assess will fail in the tool itself,
                needs_approval = False  # where the error is logged and returned to the model like any tool error
            if needs_approval:
                return {"plan": plan, "messages": messages, "call_queue": queue}
            messages.append(self._execute(spec, args, call, ctx))
            queue.pop(0)
        return {"plan": plan, "messages": messages, "call_queue": []}

    def approval(self, state: AgentState) -> dict:
        oid = state["objective_id"]
        queue = list(state["call_queue"])
        call = queue[0]
        task_key = state["current_task"]
        spec = self.registry.get(call["name"])
        args = self.registry.validate(call["name"], call["args"])
        ctx = self._ctx(state)
        if spec.name == "request_human_approval":
            reason = f"The agent asks permission: {args.action} — {args.details}"
        else:
            reason = spec.approval_reason(ctx, args) or f"Run {spec.name}"
        record = repo.create_approval(oid, task_key, call["id"], spec.name, args.model_dump(mode="json"), reason)
        if record["status"] == "pending":
            repo.set_objective_status(oid, "awaiting_approval")
            repo.log_event(oid, "approval", f"Waiting for human approval: {reason}", task_key)

        decision = interrupt({"approval_id": record["id"], "tool": spec.name, "reason": reason,
                              "arguments": args.model_dump(mode="json"), "task": task_key})

        approved = bool(decision.get("approved")) if isinstance(decision, dict) else False
        comment = (decision.get("comment") or "") if isinstance(decision, dict) else ""
        repo.set_objective_status(oid, "running")
        messages = list(state["messages"])
        if approved:
            repo.log_event(oid, "approval", f"Approved by human: {reason}", task_key)
            if spec.name == "request_human_approval":
                messages.append(self._tool_message(call, {"ok": True, "approved": True, "comment": comment}))
            else:
                messages.append(self._execute(spec, args, call, ctx))
        else:
            repo.log_event(oid, "approval", f"Rejected by human: {reason}", task_key, {"comment": comment})
            repo.log_tool_call(oid, task_key, call["id"], spec.name, args.model_dump(mode="json"), status="rejected",
                               error=f"Rejected by human. {comment}".strip())
            messages.append(self._tool_message(call, {
                "ok": False, "approved": False, "rejected_by_human": True, "comment": comment,
                "instruction": "The human rejected this action. Do not perform or retry it. Finish the subtask "
                               "without it and mention the rejection in the result."}))
        queue.pop(0)
        return {"messages": messages, "call_queue": queue}

    def recovery(self, state: AgentState) -> dict:
        oid = state["objective_id"]
        plan = copy.deepcopy(state["plan"])
        task = self._find(plan, state["current_task"])
        reason = task.get("result") or "unknown failure"
        at_limit = task["attempts"] >= self.settings.max_task_recoveries
        errors = [e for e in repo.get_errors(oid, 20) if e["task_key"] == task["id"]][:5]
        prompt = prompts.RECOVERY_PROMPT.format(
            objective=state["objective"], task_id=task["id"], title=task["title"], description=task["description"],
            reason=reason, errors="\n".join(f"- {e['tool_name'] or 'agent'}: {e['message'][:200]}" for e in errors)
            or "- none recorded", attempts=task["attempts"], max_attempts=self.settings.max_task_recoveries)
        if at_limit:
            prompt += prompts.RECOVERY_LIMIT_NOTE
        decision: RecoveryDecision | None = None
        try:
            ai = self._invoke(self.llm.bind_tools([recovery_tool_schema()]), [HumanMessage(content=prompt)], oid,
                              task["id"], "recovery")
            call = next((c for c in ai.tool_calls if c["name"] == "recovery_decision"), None)
            if call:
                decision = RecoveryDecision.model_validate(call["args"])
        except (LLMUnavailable, ValidationError) as exc:
            repo.log_error(oid, task["id"], None, "recovery_error", str(exc)[:300], 1, "fallback policy")
        if at_limit and (decision is None or decision.action == "retry"):
            if decision is None:  # no retries left and no valid choice: the subtask has failed for good
                repo.log_error(oid, task["id"], None, "task_failed", reason, task["attempts"] + 1,
                               "none: recovery limit reached")
                repo.log_event(oid, "task_failed", f"{task['id']} failed permanently: {reason[:160]}", task["id"])
                self._set_task(oid, task, "failed")
                return {"plan": plan}
            decision = RecoveryDecision(action="skip", reason=f"Retry limit reached; continuing without it. "
                                                              f"({decision.reason})"[:400])
        if decision is None:  # deterministic fallback policy when the model gives no valid decision
            decision = RecoveryDecision(action="retry" if task["attempts"] == 0 else "skip",
                                        reason="Fallback policy (no valid decision from the model).")
        repo.log_error(oid, task["id"], None, "task_failed", reason, task["attempts"] + 1,
                       f"{decision.action}: {decision.reason}"[:300])
        repo.log_event(oid, "recovery", f"Recovery for {task['id']}: {decision.action} — {decision.reason}",
                       task["id"], decision.model_dump())
        update: dict = {"plan": plan}
        if decision.action == "retry":
            task["attempts"] += 1
            task["steps"] = 0
            if decision.revised_description:
                task["description"] = decision.revised_description
            self._set_task(oid, task, "pending", None)
            task["result"] = None
            repo.sync_task(oid, task)
        elif decision.action == "skip":
            self._set_task(oid, task, "skipped", f"Skipped after failure: {reason[:500]}")
        else:
            self._set_task(oid, task, "failed")
            update.update(outcome="failed", failure_reason=f"Aborted at {task['id']}: {decision.reason}")
        return update

    def finalizer(self, state: AgentState) -> dict:
        oid = state["objective_id"]
        outcome = state.get("outcome") or "completed"
        plan = state.get("plan") or []
        artifacts = repo.get_artifacts(oid)
        approvals = repo.get_approvals(oid=oid)
        tasks_text = "\n".join(f"- {t['id']} {t['title']} [{t['status']}]: {(t.get('result') or '')[:500]}"
                               for t in plan) or "(no plan)"
        files = ", ".join(a["path"] for a in artifacts) or "none"
        appr = ", ".join(f"{a['tool_name']} → {a['status']}" for a in approvals) or "none"
        summary = None
        if plan:
            try:
                ai = self._invoke(self.llm, [HumanMessage(content=prompts.FINAL_PROMPT.format(
                    objective=state["objective"], outcome=outcome, tasks=tasks_text, artifacts=files,
                    approvals=appr))], oid, None, "final summary")
                summary = ai.content.strip() if isinstance(ai.content, str) else None
            except LLMUnavailable:
                summary = None
        if not summary:
            summary = (f"**Outcome:** {outcome}\n\n" + (f"**Reason:** {state.get('failure_reason')}\n\n"
                       if state.get("failure_reason") else "") + "**Subtasks**\n" + tasks_text)
        record = self._write_record(state, outcome, summary, plan, artifacts, approvals)
        repo.add_artifact(oid, "workflow_record", "Workflow execution record", str(record))
        repo.set_objective_status(oid, outcome, summary)
        repo.log_message(oid, None, "summary", summary)
        repo.log_event(oid, "complete", f"Workflow finished: {outcome}", None,
                       {"reason": state.get("failure_reason")})
        return {"final_summary": summary, "outcome": outcome}

    def _write_record(self, state, outcome, summary, plan, artifacts, approvals):
        oid = state["objective_id"]
        lines = [f"# Workflow record {oid}", "", f"**Objective:** {state['objective']}", f"**Outcome:** {outcome}",
                 f"**Steps used:** {state.get('total_steps', 0)}", "", "## Summary", summary, "", "## Subtasks"]
        for t in plan:
            lines += [f"### {t['id']} {t['title']} — {t['status']}",
                      f"Depends on: {', '.join(t['depends_on']) or 'nothing'} · recovery attempts: {t['attempts']}",
                      "", (t.get("result") or "").strip(), ""]
        lines += ["## Tool calls"] + [f"- {c['created_at']} {c['task_key']} `{c['tool_name']}` → {c['status']}"
                                      + (f" ({c['error'][:120]})" if c["error"] else "")
                                      for c in reversed(repo.get_tool_calls(oid))]
        lines += ["", "## Approvals"] + [f"- {a['tool_name']}: {a['status']} — {a['reason']}"
                                         + (f" (comment: {a['comment']})" if a["comment"] else "") for a in approvals]
        lines += ["", "## Errors and recovery"] + [f"- {e['task_key']} {e['error_type']}: {e['message'][:160]} → "
                                                   f"{e['recovery_action']}" for e in reversed(repo.get_errors(oid))]
        lines += ["", "## Files"] + [f"- {a['kind']}: {a['path']}" for a in artifacts]
        path = self.settings.output_dir / "reports" / f"workflow_{oid}.md"
        path.write_text("\n".join(lines), encoding="utf-8")
        return path

    # ------------------------------------------------------------------ routing

    def _route_task(self, state: AgentState) -> str:
        task = self._find(state.get("plan") or [], state.get("current_task"))
        if task is None:
            return "scheduler"
        if task["status"] == "failed":
            return "recovery"
        if task["status"] == "completed":
            return "scheduler"
        return "executor"

    def route_after_planner(self, state: AgentState) -> str:
        return "finalizer" if state.get("outcome") else "scheduler"

    def route_after_scheduler(self, state: AgentState) -> str:
        return "finalizer" if state.get("outcome") else "executor"

    def route_after_executor(self, state: AgentState) -> str:
        if state.get("call_queue"):
            return "tools"
        return self._route_task(state)

    def route_after_tools(self, state: AgentState) -> str:
        if state.get("call_queue"):
            return "approval"
        return self._route_task(state)

    def route_after_approval(self, state: AgentState) -> str:
        if state.get("call_queue"):
            return "tools"
        return self._route_task(state)

    def route_after_recovery(self, state: AgentState) -> str:
        return "finalizer" if state.get("outcome") == "failed" else "scheduler"

    def _build(self) -> StateGraph:
        g = StateGraph(AgentState)
        for name in ("planner", "scheduler", "executor", "tools", "approval", "recovery", "finalizer"):
            g.add_node(name, getattr(self, name))
        g.add_edge(START, "planner")
        g.add_conditional_edges("planner", self.route_after_planner, ["scheduler", "finalizer"])
        g.add_conditional_edges("scheduler", self.route_after_scheduler, ["executor", "finalizer"])
        g.add_conditional_edges("executor", self.route_after_executor, ["tools", "executor", "scheduler", "recovery"])
        g.add_conditional_edges("tools", self.route_after_tools, ["approval", "executor", "scheduler", "recovery"])
        g.add_conditional_edges("approval", self.route_after_approval, ["tools", "executor", "scheduler", "recovery"])
        g.add_conditional_edges("recovery", self.route_after_recovery, ["scheduler", "finalizer"])
        g.add_edge("finalizer", END)
        return g


def _normalise_plan(raw: Any) -> Any:
    """Accept small formatting slips from the model (ids like '1', a bare list) before strict validation."""
    if isinstance(raw, list):
        raw = {"tasks": raw}
    if not isinstance(raw, dict):
        raise ValueError("the plan must be an object with a 'tasks' list")
    if "_error" in raw:
        raise ValueError(raw["_error"])
    tasks = raw.get("tasks")
    if isinstance(tasks, str):
        try:
            tasks = json.loads(tasks)
        except json.JSONDecodeError as exc:
            raise ValueError("'tasks' must be a list") from exc
    if not isinstance(tasks, list):
        raise ValueError("'tasks' must be a list")

    def fix(i):
        s = str(i).strip()
        return f"T{s}" if s.isdigit() else s.upper()

    out = []
    for t in tasks:
        if isinstance(t, dict):
            t = dict(t)
            if "id" in t:
                t["id"] = fix(t["id"])
            deps = t.get("depends_on") or []
            t["depends_on"] = [fix(d) for d in (deps if isinstance(deps, list) else [deps])]
            tools = t.get("suggested_tools") or []
            t["suggested_tools"] = tools if isinstance(tools, list) else [tools]
        out.append(t)
    return {"tasks": out}
