"""Control tools. The model calls them like any tool, but the LangGraph workflow handles them itself:
update_task_status moves the plan forward; request_human_approval pauses the graph (interrupt)."""
from __future__ import annotations

from typing import Literal

from pydantic import Field

from tools.base import StrictArgs, ToolSpec


class TaskStatusArgs(StrictArgs):
    task_id: str = Field(min_length=1, max_length=10, description="Id of the current task, e.g. 'T3'.")
    status: Literal["completed", "failed"]
    result: str = Field(min_length=5, max_length=4000,
                        description="What was achieved: the key facts, numbers, file paths or draft ids that later "
                                    "tasks need (or why it failed).")


class ApprovalArgs(StrictArgs):
    action: str = Field(min_length=5, max_length=300, description="The action you want permission for.")
    details: str = Field(min_length=5, max_length=2000, description="Why, and exactly what will happen.")


TOOLS = [
    ToolSpec("update_task_status",
             "Finish the current task: mark it completed (with a result summary that later tasks will receive) "
             "or failed (with the reason). Call this exactly once when the task is done.",
             TaskStatusArgs, None, "control", control=True),
    ToolSpec("request_human_approval",
             "Ask the human operator to approve an important or irreversible action before you do it. The workflow "
             "pauses until they approve or reject.",
             ApprovalArgs, None, "control", control=True),
]
