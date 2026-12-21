"""The tool registry: the complete allowlist of what the agent can call."""
from __future__ import annotations

from tools.base import ToolRegistry


def build_registry() -> ToolRegistry:
    from tools import calculator, control, email_tools, files, report, text, web

    registry = ToolRegistry()
    for module in (web, calculator, files, report, text, email_tools, control):
        for spec in module.TOOLS:
            registry.register(spec)
    return registry
