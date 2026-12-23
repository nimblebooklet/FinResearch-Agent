"""仅有效计划可进入并行执行器。"""

from agent.planner.schema import PlanningResult, ResearchPlan
from graph.deps import Dependencies
from graph.state import AgentState


def research_plan(state: AgentState, deps: Dependencies) -> dict:
    try:
        if deps.planner is None:
            raise ValueError("缺少规划配置")
        result = deps.planner().run(state["query"], state["decision"], state["doc_id"])
    except (OSError, ValueError, KeyError, RuntimeError):
        result = PlanningResult(status="failed", message="请检查规划模型和文档目录。")
    update = {"planning": result}
    if result.status == "failed" and state["plan_only"]:
        update["error"] = result.message
    return update


def next_stage(state: AgentState) -> str:
    if state["plan_only"] or state["planning"].status in ("clarify", "missing_documents"):
        return "verify"
    return "executor" if state["planning"].plan else "plan"


def render(plan: ResearchPlan) -> str:
    lines = [f"研究计划（尚未执行）  {plan.research_goal}",
             f"研究对象  {'、'.join(plan.companies)}    期间  {'、'.join(plan.periods)}"]
    for task in plan.tasks:
        deps = "、".join(task.depends_on) or "无"
        lines.append(f"\n{task.task_id}  {task.title}    依赖  {deps}")
        lines.append(task.objective)
        lines.extend("  · " + q for q in task.queries)
    lines.append("\n执行批次  " + " → ".join("、".join(b) for b in plan.batches))
    lines.append("报告大纲  " + " / ".join(c.title for c in plan.report_outline))
    lines.extend(plan.assumptions + plan.limitations)
    return "\n".join(lines)
