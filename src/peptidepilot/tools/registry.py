"""Typed tool registry used by the ReAct loop."""
from __future__ import annotations

from dataclasses import dataclass
from time import perf_counter
from typing import Any, Callable


@dataclass(frozen=True)
class ToolSpec:
    name: str
    description: str
    parameters: dict[str, Any]
    function: Callable[..., Any]


class ToolRegistry:
    def __init__(self) -> None:
        self._tools: dict[str, ToolSpec] = {}

    def register(
        self,
        name: str,
        description: str,
        function: Callable[..., Any],
        parameters: dict[str, Any] | None = None,
    ) -> None:
        self._tools[name] = ToolSpec(name, description, parameters or {"type": "object", "properties": {}}, function)

    def names(self) -> list[str]:
        return list(self._tools)

    def catalogue(self) -> list[dict[str, Any]]:
        return [
            {"name": spec.name, "description": spec.description, "parameters": spec.parameters}
            for spec in self._tools.values()
        ]

    def openai_tools(self) -> list[dict[str, Any]]:
        tools = []
        for spec in self._tools.values():
            tools.append(
                {
                    "type": "function",
                    "function": {
                        "name": spec.name,
                        "description": spec.description,
                        "parameters": spec.parameters,
                    },
                }
            )
        tools.append(
            {
                "type": "function",
                "function": {
                    "name": "finish",
                    "description": "结束任务并返回最终候选与总结",
                    "parameters": {
                        "type": "object",
                        "properties": {"summary": {"type": "string"}},
                        "required": ["summary"],
                    },
                },
            }
        )
        return tools

    def call(self, name: str, **kwargs: Any) -> tuple[Any, float]:
        if name not in self._tools:
            raise KeyError(f"未知工具: {name}")
        started = perf_counter()
        result = self._tools[name].function(**kwargs)
        return result, round((perf_counter() - started) * 1000, 3)
