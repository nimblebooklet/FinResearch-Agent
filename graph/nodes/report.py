"""研究校验通过后才进入报告生成。"""
from dataclasses import asdict

from agent.report.package import package
from agent.report.writer import finish, generate


def write_report(state, deps):
    research = state["research"]
    row = dict(research.to_dict(), query=state["query"],
               research_plan=state["planning"].plan.model_dump())
    pack = package(row)
    if not pack.items:
        return {"report_work": None}
    draft, usage = generate(pack, deps.chat, research.summary["usage"],
                            asdict(deps.limits), state["started"]+deps.limits.timeout)
    return {"report_work": (pack, draft, usage)}


def verify_report(state, deps):
    work = state.get("report_work")
    report = finish(*work) if work else None
    if report and not report["render_verified"]:
        return {"verified": False, "error": "报告证据或引用未完整显示，已拦截。",
                "report_work": None}
    return {"report": report, "report_work": None}
