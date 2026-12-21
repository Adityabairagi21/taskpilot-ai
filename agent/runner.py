"""Runs workflows in background threads, with LangGraph's SQLite checkpointer for resuming.

* start()   – create an objective and run the graph until it finishes or pauses for approval.
* decide()  – record an approval decision and resume the paused graph with Command(resume=...).
* resume()  – continue a workflow that was interrupted (e.g. the app was closed) from its last checkpoint.
* cancel()  – stop a running workflow after its current step.
"""
from __future__ import annotations

import logging
import sqlite3
import threading
from typing import Any, Callable

from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.types import Command

from agent.graph import TaskPilotGraph
from agent.llm import make_llm
from config import Settings, get_settings
from database import repository as repo
from database.db import init_db
from tools import build_registry

log = logging.getLogger(__name__)
FINISHED = ("completed", "partial", "failed", "cancelled")


class WorkflowRunner:
    def __init__(self, settings: Settings | None = None, llm_factory: Callable[[Settings], Any] | None = None,
                 checkpointer=None):
        self.settings = settings or get_settings()
        init_db(self.settings.db_path)
        self._llm_factory = llm_factory or make_llm
        if checkpointer is None:
            conn = sqlite3.connect(self.settings.checkpoint_path, check_same_thread=False)
            checkpointer = SqliteSaver(conn)
        self.checkpointer = checkpointer
        self.registry = build_registry()
        self._threads: dict[str, threading.Thread] = {}
        self._cancel: set[str] = set()
        self._lock = threading.Lock()
        self.mark_interrupted()

    # ---------------------------------------------------------------- graph

    def _graph(self) -> TaskPilotGraph:
        return TaskPilotGraph(self._llm_factory(self.settings), self.registry, self.settings, self.checkpointer)

    def _config(self, oid: str) -> dict:
        return {"configurable": {"thread_id": oid}, "recursion_limit": self.settings.max_total_steps * 5 + 50}

    def pending_interrupt(self, oid: str) -> dict | None:
        state = self._graph_for_state().graph.get_state(self._config(oid))
        for intr in getattr(state, "interrupts", ()) or ():
            return intr.value
        return None

    def _graph_for_state(self) -> TaskPilotGraph:
        # Reading state needs a compiled graph but no working LLM.
        return TaskPilotGraph(None, self.registry, self.settings, self.checkpointer)

    def snapshot(self, oid: str) -> dict:
        state = self._graph_for_state().graph.get_state(self._config(oid))
        return {"values": state.values, "next": list(state.next),
                "interrupts": [i.value for i in getattr(state, "interrupts", ()) or ()]}

    # ---------------------------------------------------------------- execution

    def _run(self, oid: str, payload: Any) -> None:
        try:
            graph = self._graph()
        except Exception as exc:  # noqa: BLE001 - e.g. missing API key
            repo.log_error(oid, None, None, "configuration", str(exc), 1, "workflow stopped")
            repo.log_event(oid, "error", f"Cannot start: {exc}")
            repo.set_objective_status(oid, "failed", f"Configuration error: {exc}")
            return
        config = self._config(oid)
        try:
            for _update in graph.graph.stream(payload, config, stream_mode="updates"):
                if oid in self._cancel:
                    repo.set_objective_status(oid, "cancelled", "Cancelled by the user.")
                    repo.log_event(oid, "cancel", "Workflow cancelled by the user")
                    return
            state = graph.graph.get_state(config)
            if getattr(state, "interrupts", ()):
                repo.set_objective_status(oid, "awaiting_approval")
            elif not state.next:
                outcome = state.values.get("outcome") or "completed"
                obj = repo.get_objective(oid)
                if obj and obj["status"] not in FINISHED:
                    repo.set_objective_status(oid, outcome, state.values.get("final_summary"))
        except Exception as exc:  # noqa: BLE001 - keep the app alive; the run can be resumed
            log.exception("Workflow %s crashed", oid)
            repo.log_error(oid, None, None, "crash", f"{type(exc).__name__}: {str(exc)[:500]}", 1,
                           "paused; can be resumed from the last checkpoint")
            repo.log_event(oid, "error", f"Workflow stopped unexpectedly ({type(exc).__name__}); you can resume it")
            repo.set_objective_status(oid, "interrupted")
        finally:
            with self._lock:
                self._threads.pop(oid, None)
                self._cancel.discard(oid)

    def _spawn(self, oid: str, payload: Any, background: bool) -> None:
        if not background:
            self._run(oid, payload)
            return
        with self._lock:
            if oid in self._threads and self._threads[oid].is_alive():
                raise RuntimeError("This workflow is already running.")
            thread = threading.Thread(target=self._run, args=(oid, payload), name=f"workflow-{oid}", daemon=True)
            self._threads[oid] = thread
        thread.start()

    def start(self, objective: str, background: bool = True) -> str:
        objective = " ".join(objective.split())
        if len(objective) < 10:
            raise ValueError("Describe the objective in at least a few words.")
        if len(objective) > 4000:
            raise ValueError("The objective is too long (max 4000 characters).")
        oid = repo.create_objective(objective, self.settings.llm_provider, self.settings.resolved_model)
        repo.log_event(oid, "start", "Objective received")
        self._spawn(oid, {"objective_id": oid, "objective": objective, "total_steps": 0}, background)
        return oid

    def decide(self, approval_id: int, approved: bool, comment: str = "", background: bool = True) -> dict:
        record = repo.decide_approval(approval_id, approved, comment)
        if record is None:
            raise ValueError("This approval was already decided or does not exist.")
        self._spawn(record["objective_id"], Command(resume={"approval_id": approval_id, "approved": approved,
                                                            "comment": comment}), background)
        return record

    def resume(self, oid: str, background: bool = True) -> None:
        obj = repo.get_objective(oid)
        if obj is None:
            raise ValueError("Unknown workflow.")
        if obj["status"] in FINISHED:
            raise ValueError(f"This workflow is already {obj['status']}.")
        if self.pending_interrupt(oid):
            raise ValueError("This workflow is waiting for an approval decision.")
        repo.set_objective_status(oid, "running")
        repo.log_event(oid, "resume", "Resuming from the last saved checkpoint")
        self._spawn(oid, None, background)

    def retry_failed(self, oid: str, background: bool = True) -> None:
        """Manual retry from the dashboard: failed/skipped subtasks go back to pending, then resume."""
        obj = repo.get_objective(oid)
        if obj is None:
            raise ValueError("Unknown workflow.")
        graph = self._graph_for_state().graph
        config = self._config(oid)
        values = graph.get_state(config).values
        plan = [dict(t) for t in values.get("plan") or []]
        if not plan:
            raise ValueError("This workflow has no plan to retry.")
        reset = 0
        for t in plan:
            if t["status"] in ("failed", "skipped"):
                t.update(status="pending", result=None, steps=0, attempts=0)
                repo.sync_task(oid, t)
                reset += 1
        if not reset:
            raise ValueError("There are no failed or skipped subtasks to retry.")
        graph.update_state(config, {"plan": plan, "outcome": None, "failure_reason": None, "current_task": None,
                                    "call_queue": [], "total_steps": 0, "final_summary": None},
                           as_node="recovery")
        repo.clear_summary(oid)
        repo.log_event(oid, "retry", f"Manual retry of {reset} failed/skipped subtasks")
        repo.set_objective_status(oid, "running")
        self._spawn(oid, None, background)

    def cancel(self, oid: str) -> None:
        with self._lock:
            running = oid in self._threads
            self._cancel.add(oid)
        if not running:
            repo.set_objective_status(oid, "cancelled", "Cancelled by the user.")
            repo.log_event(oid, "cancel", "Workflow cancelled by the user")

    def is_running(self, oid: str) -> bool:
        with self._lock:
            t = self._threads.get(oid)
            return bool(t and t.is_alive())

    def wait(self, oid: str, timeout: float | None = None) -> None:
        t = self._threads.get(oid)
        if t:
            t.join(timeout)

    def mark_interrupted(self, minutes: int = 5) -> None:
        """After a restart nothing is running: flag workflows that were mid-run so they can be resumed."""
        for obj in repo.stale_active_objectives(minutes=minutes):
            if not self.is_running(obj["id"]):
                repo.set_objective_status(obj["id"], "interrupted")
                repo.log_event(obj["id"], "error", "The app stopped while this workflow was running; resume it to "
                                                   "continue from the last checkpoint")
