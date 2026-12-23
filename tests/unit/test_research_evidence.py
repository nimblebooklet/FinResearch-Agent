"""不调用外部服务的研究证据回归和独立样例。"""
from dataclasses import replace
from types import SimpleNamespace

import pytest

from agent.evidence.checker import derive, disclosure_only, inspect
from agent.evidence.excerpt import excerpt
from agent.evidence.recovery import contradicts, recover, supplement
from agent.evidence.strategy import lookup, statement_index
from agent.executor.budget import Budget, Limits
from agent.executor.evidence_pool import EvidencePool
from agent.executor.schema import TaskResult
from agent.executor.scope import scope_of
from agent.executor.worker import merge_context
from agent.planner.schema import EvidenceRequirement
from rag.calculator import RATIOS
from rag.compressor import CompressedEvidence, EvidenceSpan
from rag.generator import Claim, GeneratedAnswer, Status
from rag.result import RAGResult, RAGTrace
from rag.retriever import IndexedChunk
from rag.router import Task
from rag.schema import Chunk, make_chunk_id

DOCS = {"测试企业": ["a"]}
TITLE = "测试企业2022年年度报告"


def test_comparison_direction_uses_unrounded_operands_and_matching_year():
    x, y = RATIOS["净现比"]
    refs = [table(x, 1001), table(y, 1000, "E2")]
    calc = derive(requirement("净现比"), refs, DOCS, Budget(Limits()).meter())
    assert calc.calculation.value == "1.00"
    ops = calc.generated.operands
    claim = Claim("2022年经营活动产生的现金流量净额低于净利润", ("E1", "E2"))
    assert contradicts(claim, ops)
    assert contradicts(replace(claim, text="净利润高于经营活动现金流量净额"), ops)
    assert not contradicts(replace(claim, text=claim.text.replace("低于", "高于")), ops)
    assert not contradicts(replace(claim, text=claim.text.replace("2022", "2021")), ops)
    assert not contradicts(replace(claim, evidence_ids=("E1",)), ops)


def requirement(metric, scope=None, period="2022", kind="financial_fact"):
    return EvidenceRequirement(requirement_id="R1", metric=metric, scope=scope, period=period,
                               company="测试企业", evidence_type=kind)


def chunk(text, start=0, page=1, doc="a"):
    return Chunk(make_chunk_id(doc, start, text), doc, text, start, start+len(text),
                 page, "财务报表", kind="table")


def source(text, eid="E1"):
    c = chunk(text)
    return CompressedEvidence(eid, c.chunk_id, "a", TITLE, 1, c.section,
                              "table", text, (EvidenceSpan.take(c),), 1, 1., "test", 100)


def table(metric, amount, eid="E1", scope="合并", unit="元", year="2022"):
    return source(f"{scope}利润表\n单位：{unit}\n| 项目 | {year}年度 | 2021年度 |\n"
                  f"| {metric} | {amount} | 10 |", eid)


@pytest.mark.parametrize("metric,expected,unit", [
    ("净现比", "2.50", "倍"), ("流动比率", "2.50", "倍"),
    ("资产负债率", "250.00", "%"), ("毛利率", "60.00", "%"),
    ("净利率", "250.00", "%"),
])
def test_ratio_input_order_units_and_references(metric, expected, unit):
    x, y = RATIOS[metric]
    meter = Budget(Limits()).meter()
    part = derive(requirement(metric), [table(x, 100), table(y, 40, "E2")], DOCS, meter)
    c = part.calculation
    assert c.value == expected and c.unit == unit and c.evidence_ids == ("E1", "E2")
    assert meter.usage.tools == 1 and c.formula and c.scope == "合并"


def test_net_margin_is_explicit_system_calculation():
    refs = [table("净利润", "89,334,728,025.90"),
            table("营业收入", "170,899,152,276.34", "E2")]
    meter = Budget(Limits()).meter()
    part = derive(requirement("净利率", "合并"), refs, DOCS, meter)
    c = part.calculation
    assert (c.value, c.unit, c.scope) == ("52.27", "%", "合并")
    assert c.formula == "89334728025.90 ÷ 170899152276.34 × 100%"
    assert meter.usage.tools == 1


@pytest.mark.parametrize("bad", [
    {"year": "2020"}, {"unit": "万元"}, {"unit": ""}, {"scope": "母公司"},
    {"scope": ""}, {"amount": "0"}, {"metric": "归母净利润"},
])
def test_no_unsafe_ratio(bad):
    data = dict(metric="净利润", amount="40", eid="E2")
    data.update(bad)
    refs = [table("经营活动现金流量净额", 100), table(**data)]
    assert not derive(requirement("净现比"), refs, DOCS, Budget(Limits()).meter())


def test_one_complete_pair_and_two_ambiguous_pairs():
    x, y = RATIOS["净现比"]
    refs = [table(x, 30), table(y, 60, "E2"), table(x, 40, "E3", "母公司")]
    meter = Budget(Limits()).meter()
    assert derive(requirement("净现比"), refs, DOCS, meter).calculation.value == "0.50"
    refs.append(table(y, 10, "E4", "母公司"))
    assert not derive(requirement("净现比"), refs, DOCS, meter)
    assert derive(requirement("净现比", "母公司"), refs, DOCS, meter).calculation.value == "4.00"


@pytest.mark.parametrize("question", ["只查披露值", "原文直接列示的净现比", "请不要自行计算"])
def test_no_derived_value_when_disclosure_requested(question):
    assert disclosure_only(question)


def test_statement_index_precise_row_and_late_title():
    first = chunk("母公司利润表\n单位：元\n| 项目 | 附注 | 2022年度 | 2021年度 |")
    row = "| 四、净利润（净亏损以负号填列） | 15 | 11 |"
    second = chunk(row+"\n合并现金流量表\n单位：元", first.end+1, 2)
    idx = statement_index([IndexedChunk(c, TITLE, "") for c in (second, first)])
    e, = lookup(idx, "a", ("净利润",), "母公司")
    assert e.spans[0].text == "母公司利润表" and e.spans[-1].text == row
    assert inspect(requirement("净利润", "母公司"), [e], DOCS, "").value == "15"
    assert not list(lookup(idx, "a", ("净利润",), "合并"))
    assert not scope_of(source(second.text))
    assert not statement_index([IndexedChunk(first, TITLE, ""),
                                IndexedChunk(replace(second, page=4), TITLE, "")])


@pytest.mark.parametrize("separator", ["注：报表结束", "单位：万元", "| 币种：美元 | | |",
                                       "| 2023年母公司利润表 | | |", "| 项目 | 2019年 | 2018年 |"])
def test_no_cross_table_inheritance(separator):
    text = ("合并利润表\n单位：元\n| 项目 | 2022年 | 2021年 |\n"+separator+
            "\n| 净利润 | 10 | 11 |")
    assert not statement_index([IndexedChunk(chunk(text), TITLE, "")])


def test_financial_fact_rejects_lookalikes_and_conflicts():
    req = requirement("净利润", "合并")
    correct = table("净利润", 7)
    for e in [table("营业利润", 7), table("归属于母公司股东的净利润", 7),
              table("净利润", 7, year="2022年一季度"),
              table("净利润", 7, scope="母公司"), replace(correct, doc_id="x")]:
        assert inspect(req, [e], DOCS, "").status != "satisfied"
    assert inspect(req, [correct, table("净利润", 8)], DOCS, "").status == "conflict"
    assert inspect(req, [correct], {}, "").status == "unavailable"
    assert inspect(req, [correct], DOCS, "").value == "7"
    roe = table("加权平均净资产收益率（%）", "12.8")
    assert inspect(requirement("净资产收益率"), [roe], DOCS, "").unit == "%"


def test_reason_versus_amount_and_audit_actions():
    context = requirement("管理层讨论与分析", kind="narrative")
    q = "营业收入增长原因"
    assert inspect(context, [table("营业收入", 7)], DOCS, q).status != "satisfied"
    ref = source("营业收入变动原因说明：主要是产品销量增加。")
    assert inspect(context, [ref], DOCS, q).status == "satisfied"
    req = requirement("应对措施", kind="narrative")
    assert inspect(req, [source("审计应对：风险管理体系实施核查")], DOCS, "").status != "satisfied"


def test_revenue_cause_excerpt_prefers_the_reason_sentence():
    ref = source("营业收入变动原因说明：主要是本期销量增加及茅台酒主要产品销售价格调整。\n"
                 "2、收入和成本分析\n(1). 主营业务分行业、分产品情况")
    q = "分析贵州茅台2024年合并营业收入增长率及变动原因"
    assert "销量增加" in excerpt("主营业务", [ref], q)
    assert "销量增加" in excerpt("管理层讨论与分析", [ref], q)


def test_recovery_preserves_existing_facts_and_budget():
    task = SimpleNamespace(queries=["利润"])
    plan = SimpleNamespace(document_ids=DOCS, original_query="核实企业净利润")
    ctx = merge_context("利润", [[table("营业收入", 40)]])
    idx = {("a", "净利润"): [table("净利润", 20)]}
    for budget in (1, 2):
        meter = Budget(Limits(searches=budget)).meter()
        meter.reserve("retrieve", searches=1)
        pipe = SimpleNamespace(meter=meter, pool=EvidencePool())
        record = TaskResult("T1", "partial")
        new = recover(pipe, task, plan, record, [requirement("净利润")],
                      ctx, idx, merge_context)
        assert new.evidences[0] == ctx.evidences[0]
        assert len(new.evidences) == meter.usage.searches == budget
        if budget == 2:
            assert record.recovery["recovered"] == ["R1"]


def test_merge_context_protects_verified_evidence_from_token_eviction():
    target = replace(table("净利润", 20), token_count=500)
    old = [replace(source(f"无关背景{i}"), token_count=500) for i in range(5)] + [target]
    fresh = replace(table("营业成本", 30, "E9"), token_count=500)
    plain = merge_context("核实企业净利润", [old, [fresh]])
    assert not any(e.spans == target.spans for e in plain.evidences)
    protected = merge_context("核实企业净利润", [old, [fresh]],
                              protected_spans={target.spans})
    assert any(e.spans == target.spans for e in protected.evidences)


def test_recovery_keeps_satisfied_fact_under_token_pressure():
    target = replace(table("净利润", 20), token_count=500)
    old = [replace(source(f"无关背景{i}"), token_count=500) for i in range(5)] + [target]
    ctx = merge_context("核实企业净利润", [old])
    fresh = replace(table("营业收入", 40, "E9"), token_count=500)
    idx = {("a", "营业收入"): [fresh]}
    task = SimpleNamespace(queries=["核实净利润和营业收入"])
    plan = SimpleNamespace(document_ids=DOCS, original_query="核实企业净利润和营业收入")
    meter = Budget(Limits(searches=2)).meter()
    meter.reserve("retrieve", searches=1)
    pipe = SimpleNamespace(meter=meter, pool=EvidencePool())
    record = TaskResult("T1", "partial")
    reqs = [requirement("净利润"), requirement("营业收入")]
    new = recover(pipe, task, plan, record, reqs, ctx, idx, merge_context)
    assert any(e.spans == target.spans for e in new.evidences)
    assert record.recovery["before"][0]["status"] == "satisfied"
    assert record.recovery["after"][0]["status"] == "satisfied"
    assert record.recovery["protected_lost"] == []


def test_narrative_supplement_checks_claim_topic_not_just_evidence_id():
    e = source("公司面临环保风险。公司通过完善环保制度、加强环保管理降低风险。")
    ctx = merge_context("分析经营风险", [[e]])
    generated = GeneratedAnswer(
        Status.PARTIAL,
        claims=(Claim("披露：公司面临环保风险。", ("E1",)),),
        citations=(e,),
    )
    part = RAGResult("分析经营风险", Task.ANALYSIS, generated, RAGTrace())
    result = TaskResult("T1", "partial", parts=[part])
    reqs = [requirement("风险因素", kind="narrative", period="报告期"),
            requirement("应对措施", kind="narrative", period="报告期")]
    supplement(result, reqs, SimpleNamespace(
        original_query="分析经营风险", document_ids=DOCS), ctx, [])
    claims = result.parts[0].generated.claims
    assert any("完善环保制度" in c.text and "E1" in c.evidence_ids for c in claims)
