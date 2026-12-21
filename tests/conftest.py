"""Fixtures: an isolated data folder per test and a scripted stand-in LLM (no network, no API key)."""
from __future__ import annotations

import itertools
import sys
from pathlib import Path

import pytest
from langchain_core.messages import AIMessage

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from config import Settings, set_settings  # noqa: E402
from database.db import init_db  # noqa: E402

_ids = itertools.count(1)


def tc(name: str, **args) -> dict:
    return {"name": name, "args": args, "id": f"call_{next(_ids)}", "type": "tool_call"}


def calls(*tool_calls: dict) -> AIMessage:
    return AIMessage(content="", tool_calls=list(tool_calls))


def say(text: str) -> AIMessage:
    return AIMessage(content=text)


def plan(*tasks: tuple) -> AIMessage:
    """tasks: (id, title, description, depends_on)"""
    return calls(tc("submit_plan", tasks=[{"id": i, "title": t, "description": d, "depends_on": deps,
                                           "suggested_tools": []} for i, t, d, deps in tasks]))


def done(task_id: str, result: str = "Finished the subtask successfully.") -> dict:
    return tc("update_task_status", task_id=task_id, status="completed", result=result)


class ScriptedLLM:
    """Plays back AIMessages in order. An item may also be an Exception (raised) or a callable(messages)."""

    def __init__(self, script: list | None = None):
        self.script = list(script or [])
        self.seen: list[list] = []
        self.bound: list[list] = []

    def bind_tools(self, tools, **_kwargs):
        self.bound.append(tools)
        return self

    def invoke(self, messages, *_a, **_k):
        if isinstance(messages, str):
            messages = [messages]
        self.seen.append(list(messages))
        if not self.script:
            return AIMessage(content="Summary: the workflow finished.")
        item = self.script.pop(0)
        if isinstance(item, Exception):
            raise item
        if callable(item):
            return item(messages)
        return item


@pytest.fixture
def settings(tmp_path):
    s = Settings()
    s.data_dir = tmp_path / "data"
    s.llm_provider, s.llm_model = "ollama", "test-model"
    s.tavily_api_key = ""
    s.smtp_host = s.smtp_from = ""
    s.retry_backoff_seconds = 0
    s.max_tool_retries = 2
    s.max_task_recoveries = 1
    s.max_steps_per_task = 6
    s.max_total_steps = 60
    set_settings(s)
    init_db(s.db_path)
    return s


@pytest.fixture
def llm():
    return ScriptedLLM()


@pytest.fixture
def runner(settings, llm):
    from agent.runner import WorkflowRunner

    return WorkflowRunner(settings, llm_factory=lambda _s: llm)


@pytest.fixture
def ctx(settings, llm):
    from database import repository as repo
    from tools.base import ToolContext

    oid = repo.create_objective("test objective for tools", "ollama", "test-model")
    return ToolContext(oid, "T1", settings, llm)
