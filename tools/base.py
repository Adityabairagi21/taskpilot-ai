"""Tool framework: Pydantic argument models, the allowlisted registry, and the errors tools raise."""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Any, Callable

from pydantic import BaseModel, ValidationError

from config import Settings


class ToolError(Exception):
    """A tool failed in a way that retrying the same call will not fix (bad input, not found…)."""

    retryable = False


class TransientToolError(ToolError):
    """A temporary failure (timeout, network, rate limit). The runner retries these automatically."""

    retryable = True


class ArgumentError(ToolError):
    """The model sent arguments that do not match the tool's schema."""


@dataclass
class ToolContext:
    objective_id: str
    task_key: str | None
    settings: Settings
    llm: Any = None  # chat model, for tools that need the LLM (summarize_text)


@dataclass
class ToolSpec:
    name: str
    description: str
    args_model: type[BaseModel]
    func: Callable[[ToolContext, Any], dict] | None
    category: str
    # Returns a reason string when the call needs human approval before running, else None.
    approval_reason: Callable[[ToolContext, Any], str | None] | None = None
    control: bool = False  # handled by the graph itself (task status, approval requests)

    def openai_schema(self) -> dict:
        schema = self.args_model.model_json_schema()
        schema.pop("title", None)
        return {"type": "function", "function": {"name": self.name, "description": self.description,
                                                  "parameters": schema}}


@dataclass
class ToolRegistry:
    specs: dict[str, ToolSpec] = field(default_factory=dict)

    def register(self, spec: ToolSpec) -> None:
        if spec.name in self.specs:
            raise ValueError(f"duplicate tool {spec.name}")
        self.specs[spec.name] = spec

    def get(self, name: str) -> ToolSpec | None:
        return self.specs.get(name)

    def schemas(self) -> list[dict]:
        return [s.openai_schema() for s in self.specs.values()]

    def validate(self, name: str, raw_args: Any) -> BaseModel:
        spec = self.get(name)
        if spec is None:
            raise ArgumentError(f"Unknown tool '{name}'. Allowed tools: {', '.join(self.specs)}.")
        if isinstance(raw_args, str):
            try:
                raw_args = json.loads(raw_args or "{}")
            except json.JSONDecodeError as exc:
                raise ArgumentError(f"Arguments for {name} are not valid JSON.") from exc
        if not isinstance(raw_args, dict):
            raise ArgumentError(f"Arguments for {name} must be a JSON object.")
        try:
            return spec.args_model.model_validate(raw_args)
        except ValidationError as exc:
            problems = "; ".join(f"{'.'.join(str(p) for p in e['loc']) or 'arguments'}: {e['msg']}"
                                 for e in exc.errors()[:6])
            raise ArgumentError(f"Invalid arguments for {name}: {problems}") from exc


class StrictArgs(BaseModel):
    """Base for tool arguments: unknown fields are rejected."""

    model_config = {"extra": "forbid", "str_strip_whitespace": True}
