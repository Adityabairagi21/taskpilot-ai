"""Graph state and the Pydantic models the LLM must produce for plans and recovery decisions."""
from __future__ import annotations

from typing import Any, Literal, TypedDict

from pydantic import BaseModel, Field, field_validator, model_validator


class AgentState(TypedDict, total=False):
    objective_id: str
    objective: str
    plan: list[dict]             # subtasks: id, title, description, depends_on, suggested_tools, status, result...
    current_task: str | None
    messages: list[Any]          # conversation for the current subtask only (keeps the context small)
    call_queue: list[dict]       # tool calls of the last model turn still to process
    nudges: int                  # consecutive text-only replies in the current subtask
    total_steps: int
    plan_attempts: int
    outcome: str | None          # completed | partial | failed | None while running
    failure_reason: str | None
    final_summary: str | None


class PlanTask(BaseModel):
    id: str = Field(pattern=r"^T\d{1,2}$")
    title: str = Field(min_length=3, max_length=120)
    description: str = Field(min_length=10, max_length=1500)
    depends_on: list[str] = Field(default_factory=list)
    suggested_tools: list[str] = Field(default_factory=list)


class Plan(BaseModel):
    tasks: list[PlanTask] = Field(min_length=2, max_length=12)

    @model_validator(mode="after")
    def _check_graph(self):
        ids = [t.id for t in self.tasks]
        if len(set(ids)) != len(ids):
            raise ValueError("task ids must be unique")
        seen: set[str] = set()
        for t in self.tasks:
            for dep in t.depends_on:
                if dep == t.id:
                    raise ValueError(f"{t.id} cannot depend on itself")
                if dep not in ids:
                    raise ValueError(f"{t.id} depends on unknown task {dep}")
                if dep not in seen:
                    raise ValueError(f"{t.id} depends on {dep}, which comes later; order tasks so dependencies "
                                     "come first")
            seen.add(t.id)
        return self


class RecoveryDecision(BaseModel):
    action: Literal["retry", "skip", "abort"]
    reason: str = Field(min_length=3, max_length=600)
    revised_description: str | None = Field(default=None, max_length=1500)

    @field_validator("revised_description")
    @classmethod
    def _strip(cls, v):
        return v.strip() if v else v


def plan_tool_schema() -> dict:
    schema = Plan.model_json_schema()
    schema.pop("title", None)
    return {"type": "function", "function": {
        "name": "submit_plan", "description": "Submit the execution plan (ordered subtasks with dependencies).",
        "parameters": schema}}


def recovery_tool_schema() -> dict:
    schema = RecoveryDecision.model_json_schema()
    schema.pop("title", None)
    return {"type": "function", "function": {
        "name": "recovery_decision", "description": "Decide how to recover from the failed subtask.",
        "parameters": schema}}
