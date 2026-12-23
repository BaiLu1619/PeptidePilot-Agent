"""ReAct loop: Thought -> Action -> Observation until finish."""
from __future__ import annotations

import json
import uuid
from typing import Any, Callable

from peptidepilot.agent.planner import build_planner
from peptidepilot.schemas import AgentResponse, DesignConstraints, DesignRequest, TraceEvent
from peptidepilot.tools.registry import ToolRegistry
from peptidepilot.tools.runtime import ToolRuntime


def _summarize(value: Any) -> str:
    if isinstance(value, dict):
        return json.dumps(value, ensure_ascii=False)[:400]
    return str(value)[:400]


class PeptidePilotAgent:
    def run(
        self,
        request: DesignRequest,
        on_event: Callable[[TraceEvent], None] | None = None,
    ) -> AgentResponse:
        provider = request.provider or "auto"
        runtime = ToolRuntime(request.prompt, "openai" if provider == "openai" else "rules", request.generator_backend)
        if provider == "auto":
            runtime.provider = "rules"
        registry = ToolRegistry()
        registry.register("compile_constraints", "把自然语言翻译成结构化设计约束", runtime.compile_constraints)
        registry.register(
            "generate_candidates",
            "调用 AMP-Diffusion、ESM-2 或 BB-AMP 生成候选",
            runtime.generate_candidates,
            {
                "type": "object",
                "properties": {
                    "backend": {"type": "string", "enum": ["amp-diffusion", "esm2", "bb-amp"]},
                    "count": {"type": "integer"},
                },
            },
        )
        registry.register("validate_candidates", "验证候选序列与长度约束", runtime.validate_candidates)
        registry.register("evaluate_candidates", "评估 AMP 倾向、溶血风险和毒性风险", runtime.evaluate_candidates)
        registry.register("pareto_select", "按多目标 Pareto 前沿筛选候选", runtime.pareto_select)

        planner = build_planner(provider, runtime, registry)
        if getattr(planner, "name", "") == "openai":
            runtime.provider = "openai"
        elif provider == "openai":
            runtime.provider = "openai"

        trace: list[TraceEvent] = []
        plan = [
            "编译自然语言约束",
            "按需调用生成后端",
            "验证并评价候选",
            "必要时换后端重试",
            "Pareto 筛选并返回结果",
        ]

        def emit(event: TraceEvent) -> None:
            trace.append(event)
            if on_event:
                on_event(event)

        observation = None
        finished = False
        summary = ""
        for step in range(1, request.max_steps + 1):
            decision = planner.decide(observation)
            emit(TraceEvent(step=len(trace) + 1, kind="thought", content=decision.thought))
            if decision.finish or decision.tool == "finish":
                summary = str(decision.arguments.get("summary") or decision.thought)
                emit(TraceEvent(step=len(trace) + 1, kind="final", tool="finish", content=summary))
                finished = True
                break
            emit(
                TraceEvent(
                    step=len(trace) + 1,
                    kind="action",
                    tool=decision.tool,
                    content=json.dumps(decision.arguments, ensure_ascii=False),
                )
            )
            try:
                result, duration = registry.call(decision.tool or "", **decision.arguments)
                observation = _summarize(result)
                status = "completed"
            except Exception as exc:
                result = {"error": f"{type(exc).__name__}: {exc}"}
                observation = result["error"]
                duration = 0.0
                status = "failed"
            emit(
                TraceEvent(
                    step=len(trace) + 1,
                    kind="observation",
                    tool=decision.tool,
                    content=observation,
                    duration_ms=duration,
                    status=status,
                )
            )
            if hasattr(planner, "observe"):
                planner.observe(decision.tool or "", result)

        if not finished:
            if runtime.constraints is None:
                runtime.compile_constraints()
            if not runtime.ranked:
                if not runtime.raw_candidates:
                    runtime.generate_candidates()
                runtime.evaluate_candidates()
                runtime.pareto_select()
            summary = "达到最大步数后返回当前筛选结果。"
            emit(TraceEvent(step=len(trace) + 1, kind="final", tool="finish", content=summary))

        constraints = runtime.constraints or DesignConstraints()
        ranked = runtime.ranked
        if not ranked and runtime.evaluated:
            runtime.pareto_select()
            ranked = runtime.ranked
        passing = sum(item.constraint_satisfied for item in ranked)
        pareto = sum(item.pareto_front for item in ranked)
        summary = (
            f"ReAct Agent 完成 {len([e for e in trace if e.kind == 'action'])} 次工具调用，"
            f"返回 {len(ranked)} 条候选；其中 {passing} 条满足阈值，{pareto} 条位于 Pareto 前沿。"
        )
        if trace and trace[-1].kind == "final":
            trace[-1].content = summary
        return AgentResponse(
            run_id=f"PP-{uuid.uuid4().hex[:10].upper()}",
            prompt=request.prompt,
            provider=getattr(planner, "name", runtime.provider),
            constraints=constraints,
            plan=plan,
            trace=trace,
            candidates=ranked,
            summary=summary,
            extras={"generation_rounds": runtime.generation_rounds, "pool": len(runtime.raw_candidates)},
        )

    @staticmethod
    def tools() -> list[dict[str, Any]]:
        runtime = ToolRuntime("demo", "rules", None)
        registry = ToolRegistry()
        registry.register("compile_constraints", "把自然语言翻译成结构化设计约束", runtime.compile_constraints)
        registry.register("generate_candidates", "调用生成后端产生候选", runtime.generate_candidates)
        registry.register("validate_candidates", "验证候选序列", runtime.validate_candidates)
        registry.register("evaluate_candidates", "评估多目标性质", runtime.evaluate_candidates)
        registry.register("pareto_select", "Pareto 筛选", runtime.pareto_select)
        return registry.catalogue()
