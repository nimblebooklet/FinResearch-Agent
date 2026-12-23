"""进入研究执行器前扣除路由、规划的用量及已用时间。"""

from dataclasses import replace
from time import monotonic

from agent.executor.executor import execute_plan
from agent.report.prompt import INPUT_LIMIT, OUTPUT_LIMIT
from graph.deps import Dependencies
from graph.state import AgentState


def executor(state: AgentState, deps: Dependencies):
    limits = replace(deps.limits, workers=state.get("workers") or deps.limits.workers)
    if state.get("reports") and limits.calls >= 6 and limits.tokens >= 2*(INPUT_LIMIT+OUTPUT_LIMIT):
        limits = replace(limits, calls=limits.calls-2,
                         tokens=limits.tokens-INPUT_LIMIT-OUTPUT_LIMIT)
    planning = state["planning"]
    decision = state["decision"]
    try:
        pipeline = deps.pipeline()
        research = execute_plan(
            planning.plan, pipeline, limits,
            prior_calls=decision.calls+planning.calls,
            prior_tokens=(decision.tokens or 0)+planning.tokens,
            elapsed=monotonic()-state["started"],
        )
    except (RuntimeError, ValueError, KeyError, OSError):
        return {"error": "研究执行失败，请检查索引、接口和研究计划。"}
    executed = planning.plan.model_copy(update={"executed": any(
        t["start_ms"] is not None for t in research.tasks
    )})
    return {"research": research, "planning": planning.model_copy(update={"plan": executed})}
