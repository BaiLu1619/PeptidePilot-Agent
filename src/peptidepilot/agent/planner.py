"""LLM tool-calling planner and offline ReAct planner."""
from __future__ import annotations

import json
import os
from typing import Any

from peptidepilot.agent.prompts import SYSTEM_PROMPT
from peptidepilot.tools.registry import ToolRegistry
from peptidepilot.tools.runtime import ToolRuntime


class PlannerDecision:
    def __init__(self, thought: str, tool: str | None, arguments: dict[str, Any] | None = None, finish: bool = False):
        self.thought = thought
        self.tool = tool
        self.arguments = arguments or {}
        self.finish = finish


class RuleReActPlanner:
    """Deterministic ReAct policy used when no LLM key is configured."""

    name = "rules"

    def __init__(self, runtime: ToolRuntime):
        self.runtime = runtime
        self.stage = 0
        self.retried = False

    def decide(self, observation: str | None = None) -> PlannerDecision:
        runtime = self.runtime
        if self.stage == 0:
            self.stage = 1
            return PlannerDecision("先把自然语言需求编译成结构化设计约束。", "compile_constraints")
        if self.stage == 1:
            self.stage = 2
            backend = None
            if runtime.constraints and runtime.constraints.generator_backend != "auto":
                backend = runtime.constraints.generator_backend
            return PlannerDecision("按约束调用生成后端产生候选肽。", "generate_candidates", {"backend": backend} if backend else {})
        if self.stage == 2:
            self.stage = 3
            return PlannerDecision("检查序列合法性和长度是否满足约束。", "validate_candidates")
        if self.stage == 3:
            self.stage = 4
            return PlannerDecision("计算 AMP 倾向、溶血风险和毒性风险。", "evaluate_candidates")
        if self.stage == 4:
            passing = 0
            valid = 0
            if runtime.evaluated and runtime.constraints:
                valid = sum(item.valid for item in runtime.evaluated)
                passing = sum(
                    item.valid
                    and item.scores["amp_score"] >= runtime.constraints.min_amp_score
                    and item.scores["hemolysis_risk"] <= runtime.constraints.max_hemolysis_risk
                    and item.scores["toxicity_risk"] <= runtime.constraints.max_toxicity_risk
                    for item in runtime.evaluated
                )
            need = runtime.constraints.count if runtime.constraints else 8
            if not self.retried and (valid < need or passing < max(1, need // 3)):
                self.retried = True
                self.stage = 2
                current = runtime.constraints.generator_backend if runtime.constraints else "auto"
                alt = "esm2" if current != "esm2" else "amp-diffusion"
                if runtime.backend_override and runtime.backend_override != "auto":
                    alt = runtime.backend_override
                return PlannerDecision(
                    f"当前有效或达标候选不足，改用 {alt} 再生成一轮。",
                    "generate_candidates",
                    {"backend": alt},
                )
            self.stage = 5
            return PlannerDecision("对候选做 Pareto 非支配排序并筛选。", "pareto_select")
        return PlannerDecision("工具链已经完成，整理最终候选。", "finish", {"summary": "工具链已经完成，整理最终候选。"}, finish=True)


class OpenAIReActPlanner:
    name = "openai"

    def __init__(self, registry: ToolRegistry):
        from openai import OpenAI

        self.client = OpenAI(
            api_key=os.environ.get("OPENAI_API_KEY"),
            base_url=os.environ.get("OPENAI_BASE_URL") or None,
        )
        self.model = os.environ.get("OPENAI_MODEL", "gpt-4o-mini")
        self.registry = registry
        self.messages: list[dict[str, Any]] = [{"role": "system", "content": SYSTEM_PROMPT}]

    def start(self, prompt: str) -> None:
        self.messages.append({"role": "user", "content": prompt})

    def decide(self, observation: str | None = None) -> PlannerDecision:
        response = self.client.chat.completions.create(
            model=self.model,
            messages=self.messages,
            tools=self.registry.openai_tools(),
            tool_choice="auto",
        )
        message = response.choices[0].message
        thought = message.content or "继续调用工具完成设计任务。"
        tool_calls = message.tool_calls or []
        self.messages.append(
            {
                "role": "assistant",
                "content": message.content,
                "tool_calls": [call.model_dump() for call in tool_calls] if tool_calls else None,
            }
        )
        if not tool_calls:
            return PlannerDecision(thought, "finish", {"summary": thought}, finish=True)
        call = tool_calls[0]
        arguments = json.loads(call.function.arguments or "{}")
        self._pending_id = call.id
        if call.function.name == "finish":
            return PlannerDecision(thought, "finish", arguments, finish=True)
        return PlannerDecision(thought, call.function.name, arguments)

    def observe(self, tool: str, result: Any) -> None:
        self.messages.append(
            {
                "role": "tool",
                "tool_call_id": getattr(self, "_pending_id", "tool"),
                "content": json.dumps(result, ensure_ascii=False, default=str)[:4000],
            }
        )


def build_planner(provider: str, runtime: ToolRuntime, registry: ToolRegistry):
    selected = provider
    if selected == "auto":
        selected = "openai" if os.environ.get("OPENAI_API_KEY") else "rules"
    if selected == "openai":
        planner = OpenAIReActPlanner(registry)
        planner.start(runtime.prompt)
        return planner
    return RuleReActPlanner(runtime)
