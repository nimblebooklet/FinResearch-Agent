"""证据边界、预算、依赖回归。"""
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from threading import Barrier
from types import SimpleNamespace

import pytest

from agent.evidence.checker import inspect
from agent.evidence.matcher import attach_period, period_index
from agent.evidence.schema import Finding
from agent.evidence.strategy import batch_targets
from agent.executor.budget import Budget, Limits, StopWork
from agent.executor.schema import TaskResult
from agent.executor.worker import dependency_inputs
from agent.planner.schema import EvidenceRequirement
from rag.compressor import CompressedEvidence, EvidenceSpan
from rag.schema import Chunk, make_chunk_id

DOCS = {"甲": ["a"]}


def item(text, doc="a"):
    c = Chunk(make_chunk_id(doc, 0, text), doc, text, 0, len(text), 2, "经营风险")
    return SimpleNamespace(chunk=c)


def ref(text):
    c = item(text).chunk
    return CompressedEvidence("E1", c.chunk_id, "a", "甲招股书", 2, c.section,
                              "text", text, (EvidenceSpan.take(c),), 1, 1., "test", len(text))


def req(metric, kind="financial_fact", period="2021"):
    return EvidenceRequirement(requirement_id="R1", company="甲", period=period, metric=metric,
                               scope=None, evidence_type=kind)


def test_receivable_net_row_only_and_shifted_columns():
    head = "单位：万元\n| | 项目 | | 2022年 | | 2021年 | 2020年 |\n"
    gross = head+"|应收账款余额| |120| |90| |80|\n"
    assert inspect(req("应收账款"), [ref(gross)], DOCS, "").status != "satisfied"
    net = gross+"|应收账款净额| |119| |89| |79|"
    assert inspect(req("应收账款"), [ref(net)], DOCS, "").value == "89"


def test_series_needs_real_period_definition():
    source = ref("报告期各期末，公司货币资金分别为10万元、15万元及18万元。")
    definition = "| 报告期 | 指 | 2020年度、2021年度、2022年度 |"
    for items in [[], [item(definition, "b")], [item(definition.replace("2020", "2023"))],
                  [item(definition), item(definition.replace("2020", "2019"))]]:
        assert attach_period(source, period_index(items)) == source
    e = attach_period(source, period_index([item(definition)]))
    assert e.spans[-1].text == definition
    assert inspect(req("货币资金"), [e], DOCS, "").value == "15"
    shorter = ref("报告期各期末，公司货币资金分别为10万元及18万元。")
    e = attach_period(shorter, period_index([item(definition)]))
    assert inspect(req("货币资金"), [e], DOCS, "").status != "satisfied"


@pytest.mark.parametrize("text,expected", [
    ("公司针对原材料供应风险，建立供应商管理制度。", True),
    ("公司拟采取的应对措施 □ 适用 √ 不适用。公司建立供应商管理制度。", False),
    ("审计应对：检查企业实施的安全生产风险管理措施", False),
    ("公司经营活动受汇率风险影响。", False),
])
def test_operating_risk_actions(text, expected):
    f = inspect(req("应对措施", "narrative", "报告期"), [ref(text)], DOCS, "经营风险及应对")
    assert (f.status == "satisfied") == expected


def test_dynamic_budget_protects_pending_and_running_tasks():
    b = Budget(Limits(searches=5, tools=5))
    b.protect([SimpleNamespace(task_id=i, queries=["甲", "乙"]) for i in (1, 2)])
    a, other = b.meter(1), b.meter(2)
    a.reserve("first", searches=2, tools=2)
    a.recovery_round()
    a.reserve("extra", searches=1, tools=1)
    with pytest.raises(StopWork, match="保留"):
        a.reserve("extra", searches=1, tools=1)
    other.reserve("first", searches=2, tools=2)
    assert b.total.searches == b.total.tools == 5
    with pytest.raises(StopWork):
        a.recovery_round()


def test_four_search_cap_including_supplements():
    meter = Budget(Limits()).meter("one")
    meter.reserve("primary", searches=2)
    meter.recovery_round()
    meter.reserve("extra", searches=2)
    with pytest.raises(StopWork):
        meter.reserve("excess", searches=1)


def test_gaps_ordered_per_company():
    docs = {"甲": ["a"], "乙": ["b"]}
    requests = [req("净利润"), *(req(name).model_copy(update={"company": "乙"})
                              for name in ("营业收入", "营业成本"))]
    gaps = [inspect(r, [], docs, "") for r in requests]
    actions = list(batch_targets(requests, gaps, "", docs, {}, True))
    assert [d for d, _, _ in actions] == ["b", "a"]


def test_parent_partial_only_shares_the_required_bound_fact():
    one, two = ref("irrelevant"), ref("supported")
    parent = TaskResult("T1", "partial", parts=[
        SimpleNamespace(citations=[one]), SimpleNamespace(citations=[two])],
        findings=[Finding("R1", "missing"),
                  Finding("R2", "satisfied", evidence_ids=("E1",), part=1)])
    trace, refs = dependency_inputs(parent, {"R2", "R3"}, ["R1", "R2"])
    assert trace["received"] == ["R2"] and not trace["unresolved"] and refs == [two]
    trace, refs = dependency_inputs(parent, {"R1"}, ["R1", "R2"])
    assert trace["unresolved"] == ["R1"] and not refs
    trace, refs = dependency_inputs(parent, {"R3"}, ["R1", "R2"])
    assert not trace["required"] and not refs


def test_unbound_parent_evidence_never_exempts_retrieval():
    parent = TaskResult("T1", "completed", parts=[SimpleNamespace(citations=[ref("x")])],
                        findings=[Finding("R1", "satisfied", evidence_ids=("E2",))])
    trace, refs = dependency_inputs(parent, {"R1"}, ["R1"])
    assert trace["unresolved"] == ["R1"] and not refs


def test_financial_risks_do_not_stand_in_for_operating_risk_controls():
    text = "公司经营活动存在汇率风险。公司开展风险管理。"
    e = replace(ref(text), section="金融工具的风险")
    for metric in ("风险因素", "应对措施"):
        f = inspect(req(metric, "narrative", "报告期"), [e], DOCS, "经营风险及应对")
        assert f.status != "satisfied"


def test_competing_rounds_do_not_starve_queued_task():
    budget = Budget(Limits(searches=5))
    budget.protect([SimpleNamespace(task_id=i, queries=["甲", "乙"]) for i in range(3)])
    ready = Barrier(2)

    def run(i):
        meter = budget.meter(i)
        meter.reserve("first", searches=1)
        meter.recovery_round()
        ready.wait(timeout=3)
        try:
            meter.reserve("extra", searches=1)
        except StopWork:
            return 0
        return 1

    with ThreadPoolExecutor(2) as pool:
        assert sum(pool.map(run, (0, 1))) == 1
    budget.meter(2).reserve("first", searches=2)
    assert budget.total.searches == 5


def test_series_amount_cannot_be_matched_as_ratio_or_outside_period():
    e = ref("报告期各期，公司综合毛利率分别为40%、30%及20%。")
    anchored = attach_period(e, period_index([item("|报告期|指|2020年度、2021年度、2022年度|")]))
    assert inspect(req("毛利率"), [anchored], DOCS, "").value == "30"
    assert inspect(req("毛利率", period="2019"), [anchored], DOCS, "").status != "satisfied"
    assert inspect(req("毛利率"), [e], DOCS, "").status != "satisfied"
