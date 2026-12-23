from types import SimpleNamespace as NS

import pytest

from agent.evidence.fast import exact
from agent.evidence.inventory import inventory_index
from agent.evidence.matcher import amounts
from agent.planner.domain import Context
from agent.planner.priorities import allowed_metrics, classify, requested
from agent.planner.schema import Draft
from agent.planner.validator import compile_plan
from agent.report.coverage import check_render, reconcile
from agent.report.schema import Package
from rag.retriever import IndexedChunk
from rag.router import route
from rag.schema import Chunk, make_chunk_id


def test_direct_turnover_keeps_legacy_flags():
    reqs = [NS(metric=m, required=True, comparison=False)
            for m in ["存货周转率", "营业成本", "存货", "货币资金"]]
    classify("请列示存货周转率", reqs)
    assert [r.priority for r in reqs] == ["required", "optional", "optional", "optional"]
    classify("请计算存货周转率", reqs)
    assert [r.priority for r in reqs] == ["required", "supporting", "supporting", "optional"]
    assert all(r.required for r in reqs)


def test_keep_requested_concepts_separate():
    assert "经营活动现金流量净额" in requested("分析盈利能力、偿债能力和现金流")
    assert "营业成本" not in requested("分析营业收入、净利润及盈利能力")
    assert requested("比较营业收入和营业总收入") == ["营业收入", "营业总收入"]
    assert requested("归母净利润及净利润") == ["归母净利润", "净利润"]
    assert requested("存货周转率与存货余额") == ["存货周转率", "存货账面余额"]
    assert requested("营业收入同比增长率和变动原因") == [
        "营业收入增长率", "管理层讨论与分析", "主营业务"
    ]


def test_p57_scope_guard_keeps_gold_context_but_drops_unrequested_ratios():
    q10 = "分别分析贵州茅台2024年母公司和合并口径的净利润，独立列示"
    allowed = allowed_metrics(q10)
    assert allowed == {"营业收入", "营业成本", "净利润"}
    ctx = Context(q10, {"a": "贵州茅台2024年年度报告"}, ["贵州茅台"], ["2024"],
                  ["合并", "母公司"], [])
    draft = Draft.model_validate({
        "research_goal": "核对净利润", "companies": ["贵州茅台"], "tasks": [{
            "task_id": "T1", "title": "盈利水平", "objective": "核对净利润",
            "dimension": "盈利能力",
            "metrics": ["营业收入", "营业成本", "净利润", "毛利率", "净资产收益率"],
            "depends_on": []}]})
    plan = compile_plan(ctx, draft, ["贵州茅台"], [])
    assert plan.tasks[0].metrics == ["营业收入", "营业成本", "净利润"]
    assert {r.metric for r in plan.evidence_requirements} == {"营业收入", "营业成本", "净利润"}

    q24 = "请生成贵州茅台2024年合并口径的年度盈利研究报告，列示营业收入、营业成本及净利润。"
    assert allowed_metrics(q24) == {"营业收入", "营业成本", "净利润"}
    q8 = "分析贵州茅台2024年经营活动现金流量净额变动原因"
    assert {"经营活动现金流量净额", "净利润", "净现比", "管理层讨论与分析"} <= allowed_metrics(q8)


def test_p57_revenue_cause_task_is_qualitative_and_scope_limited():
    q = "分析贵州茅台2024年合并营业收入增长率及变动原因"
    ctx = Context(q, {"a": "贵州茅台2024年年度报告"}, ["贵州茅台"], ["2024"], ["合并"], [])
    draft = Draft.model_validate({
        "research_goal": "核对收入增长及原因", "companies": ["贵州茅台"], "tasks": [
            {"task_id": "T1", "title": "营业收入增长率", "objective": "核对同比",
             "dimension": "成长能力",
             "metrics": ["营业收入", "净利润", "营业收入增长率", "净利润增长率"],
             "depends_on": []},
            {"task_id": "T2", "title": "营业收入增长率变动原因", "objective": "分析变动原因",
             "dimension": "成长能力",
             "metrics": ["管理层讨论与分析", "主营业务"], "depends_on": ["T1"]},
        ]})
    plan = compile_plan(ctx, draft, ["贵州茅台"], [])
    assert plan.tasks[0].metrics == ["营业收入", "营业收入增长率"]
    assert plan.tasks[1].metrics == ["营业收入", "管理层讨论与分析", "主营业务"]
    assert "主营业务" in plan.tasks[1].queries[0]
    assert "净利润" not in {m for t in plan.tasks for m in t.metrics}
    assert "净利润增长率" not in {m for t in plan.tasks for m in t.metrics}
    assert plan.tasks[1].evidence_ids
    narratives = [r for r in plan.evidence_requirements
                  if r.metric in ("管理层讨论与分析", "主营业务")]
    assert narratives and all(r.scope is None for r in narratives)


def test_p57_narrowed_planner_keeps_required_evaluation_context():
    q10 = "分别分析贵州茅台2024年母公司和合并口径的净利润，独立列示"
    ctx = Context(q10, {"a": "贵州茅台2024年年度报告"}, ["贵州茅台"], ["2024"],
                  ["合并", "母公司"], [])
    draft = Draft.model_validate({
        "research_goal": "分别列示净利润", "companies": ["贵州茅台"], "tasks": [{
            "task_id": "T1", "title": "净利润", "objective": "列示净利润",
            "dimension": "盈利能力", "metrics": ["净利润"], "depends_on": []}]})
    plan = compile_plan(ctx, draft, ["贵州茅台"], [])
    assert plan.tasks[0].metrics == ["净利润", "营业收入", "营业成本"]

    q4 = "比较贵州茅台2023年和2024年的经营现金流量变化"
    ctx = Context(q4, {"a": "贵州茅台2024年年度报告"}, ["贵州茅台"], ["2023", "2024"],
                  [None], [])
    draft = Draft.model_validate({
        "research_goal": "比较现金流变化", "companies": ["贵州茅台"], "tasks": [{
            "task_id": "T1", "title": "现金流变化", "objective": "比较现金流",
            "dimension": "现金流", "metrics": ["经营活动现金流量净额"], "depends_on": []}]})
    plan = compile_plan(ctx, draft, ["贵州茅台"], [])
    assert plan.tasks[0].metrics == ["经营活动现金流量净额", "净利润", "净现比"]


def indexed(lines, start=0, page=1):
    c = Chunk(make_chunk_id("d", start, lines), "d", lines, start, start+len(lines),
              page, "财务报告")
    return IndexedChunk(c, "中芯国际年度报告", lines)


@pytest.mark.parametrize(("net", "page", "ok"), [("90", 2, True), ("91", 2, False),
                                                ("90", 4, False)])
def test_inventory(net, page, ok):
    title = indexed("（一）存货\n单位：万元")
    rows = indexed("|期间|项目|账面余额|跌价准备|账面净值|占合计净额比例|\n"
                   "|2021年12月31日|库存商品|100|10|90|100%|\n"
                   f"||合计|100|10|{net}|100%|", title.chunk.end+1, page)
    refs = list(inventory_index([title, rows]))
    retr = NS(doc_titles={"d": title.doc_title}, by_id={"a": title, "b": rows})
    question = "中芯国际2021年存货余额是多少万元？"
    pair = exact(question, route(question), None, retr)
    if ok:
        assert "存货账面余额为100万元" in pair[0].answer
    else:
        assert pair is None
    for name, expected in zip(("存货账面余额", "存货跌价准备", "存货账面净值"),
                              ("100", "10", "90"), strict=True):
        req = NS(metric=name, company="中芯国际", period="2021", scope="")
        assert [op.value for e in refs for op in amounts(req, e)] == ([expected] if ok else [])
        if refs:
            req.scope = "母公司"
            assert not list(amounts(req, refs[0]))


def test_distinct_profit_and_income():
    item = indexed("合并利润表\n单位：元\n|项目|2022年度|2021年度|\n"
                   "|一、营业总收入|120|90|\n|其中：营业收入|100|80|\n"
                   "|净利润|50|30|\n|1.归属于母公司股东的净利润|40|25|")
    retr = NS(doc_titles={"d": item.doc_title}, by_id={"a": item})
    for metric, value in [("营业总收入", "120"), ("营业收入", "100"),
                          ("归母净利润", "40"), ("净利润", "50")]:
        query = f"中芯国际2022年合并{metric}是多少元？"
        r, _ = exact(query, route(query), None, retr)
        assert metric+"为"+value+"元" in r.answer


def test_restore_only_matching_original_and_check_output():
    item = indexed("合并利润表\n单位：元\n|项目|2022年度|2021年度|\n|净利润|50|30|")
    retr = NS(doc_titles={"d": item.doc_title}, by_id={"a": item})
    q = "中芯国际2022年合并净利润是多少元？"
    result, _ = exact(q, route(q), None, retr)
    plan = dict(original_query=q, companies=["中芯国际"], periods=["2022"],
                document_ids={"中芯国际": ["d"]}, tasks=[dict(task_id="T1", metrics=["净利润"])])
    pack = Package(q, {"T1": "利润"}, {}, [], {})
    refs = {"E1": result.citations[0]}
    coverage = reconcile(plan, refs, pack.items, pack.gaps, set())
    assert coverage[0]["status"] == "recovered"
    assert check_render(pack, result.answer)
    assert not check_render(pack, result.answer.replace("合并", "母公司"))
    assert not check_render(pack, result.answer.replace("[E1]", ""))
    assert not check_render(pack, result.answer.replace("50元", "30元"))
    blockers = {("中芯国际", "2022", "合并", "净利润")}
    assert reconcile(plan, refs, {}, [], blockers)[0]["status"] == "conflict"
    plan["document_ids"]["中芯国际"] = ["other"]
    assert reconcile(plan, refs, {}, [], set())[0]["status"] == "missing"


@pytest.mark.parametrize(("subtotal", "valid"), [("35.01", True), ("35.00", False)])
def test_independent_column_confirmation(subtotal, valid):
    item = indexed("存货\n单位：万元\n|期间|项目|账面余额|跌价准备|账面净值|占合计净额比例|\n"
                   "|2020年12月31日|原材料|40.00|5.00|"+subtotal+"|40%|\n"
                   "||产成品|60.00|5.00|55.00|60%|\n||合计|100.00|10.00|90.01|100%|")
    retr = NS(doc_titles={"d": item.doc_title}, by_id={"a": item})
    q = "中芯国际2020年存货净值是多少万元？"
    result = exact(q, route(q), None, retr)
    if valid:
        assert "90.01万元" in result[0].answer and "相差0.01万元" in result[0].answer
    else:
        assert not result
