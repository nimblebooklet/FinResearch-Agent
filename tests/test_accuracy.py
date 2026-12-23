"""合成的两种口径和两年数据，不依赖线上评测目录。"""
from dataclasses import asdict, replace
from time import monotonic
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from agent.evidence.decision import missing_subject, request
from agent.evidence.excerpt import excerpt
from agent.evidence.fast import evidence_context, exact, parse
from agent.report.package import growth_items
from agent.report.schema import Item, Package
from agent.report.writer import finish, generate
from agent.router.rules import rules
from agent.router.schema import RouterInput
from rag.retriever import IndexedChunk
from rag.router import route
from rag.schema import Chunk, make_chunk_id


def local(scopes=("合并", "母公司")):
    by_id = {}
    start = 0
    for i, scope in enumerate(scopes):
        text = (f"{scope}利润表\n单位：元\n| 项目 | 2022年度 | 2021年度 |\n"
                f"| 营业收入 | {110+i} | 100 |")
        chunk = Chunk(make_chunk_id("doc", start, text), "doc", text, start, start+len(text),
                      10+i, "财务报告")
        by_id[chunk.chunk_id] = IndexedChunk(chunk, "贵州茅台年报", text)
        start += len(text)+1
    return SimpleNamespace(doc_titles={"doc": "贵州茅台年报"}, by_id=by_id)


@pytest.mark.parametrize(("scope", "value"), [("合并", "110"), ("母公司", "111")])
def test_bound_amount(scope, value):
    q = f"茅台2022年{scope}口径的营业收入是多少元？"
    r, ctx = exact(q, route(q), None, local())
    assert r.status == "answered" and value+"元" in r.answer
    assert len(ctx.evidences) == 1 and ctx.evidences[0].spans[0].text == scope+"利润表"
    assert not r.trace.chat_calls


def test_growth_and_scope():
    q = "茅台2022年母公司营业收入同比增长率是多少？"
    result, _ = exact(q, route(q), None, local())
    assert result.calculation.value == "11.00" and len(result.generated.operands) == 2
    assert not exact(q, route(q), "other", local())


def test_growth_report_binds_both_years_and_formula():
    q = "茅台2022年母公司营业收入同比增长率是多少？"
    result, _ = exact(q, route(q), None, local())
    part = result.to_dict()
    row = {"tasks": [{"task_id": "T1", "results": [part]}],
           "citations": [asdict(e) for e in result.citations]}
    current = Item("F1", "T1", "贵州茅台", "2022", "母公司", "营业收入",
                   "111", "元", ("E1",))
    prior = replace(current, id="F2", value="100", period="2021")
    facts = {"F1": current, "F2": prior}
    assert [item.value for item in growth_items(row, facts)] == ["11.00"]
    assert not list(growth_items(row, {"F1": current}))
    assert not list(growth_items(row, dict(facts, F2=replace(prior, scope="合并"))))
    part["calculation"]["formula"] = "111 + 100"
    assert not list(growth_items(row, facts))


@pytest.mark.parametrize("q", [
    "茅台2022年一季度营业收入是多少？", "茅台2022年营业收入和净利润是多少？",
    "茅台2022年合并营业收入占比是多少？",
    "茅台2022年营业收入较2019年增长率是多少？", "茅台2022年合并净利润是多少万元？",
])
def test_skip_unsupported(q):
    assert not parse(q, route(q))


def test_attributed_profit_never_uses_net_profit():
    q = "茅台2022年归母净利润是多少？"
    assert parse(q, route(q)).metric == "归母净利润"
    assert not exact(q, route(q), None, local())


@pytest.mark.parametrize(("scopes", "status"), [
    (("合并", "母公司"), "ambiguous"), (("合并", "合并"), "conflict"),
])
def test_do_not_guess(scopes, status):
    q = "贵州茅台2022年营业收入是多少元？"
    r, _ = exact(q, route(q), None, local(scopes))
    assert r.status == status and len(r.citations) == 2
    assert request(r.status).startswith("请")


@pytest.mark.parametrize(("year", "status"), [(2023, "partial"), (2026, "insufficient")])
def test_missing_period(year, status):
    q = f"茅台{year}年合并营业收入同比增长率是多少？"
    pipe = Mock()
    pipe.retrieve.return_value = evidence_context(q, route(q), "doc", ())
    r, _ = exact(q, route(q), None, local(), pipe)
    assert r.status == status and not r.calculation and str(year) in r.answer
    assert bool(r.citations) == (status == "partial")
    pipe.retrieve.assert_called_once()


def test_company_filter():
    assert missing_subject("示例科技2022年净利润是多少？", local().doc_titles) == "示例科技"
    assert not missing_subject("茅台2022年净利润是多少？", local().doc_titles)
    assert missing_subject("研究示例科技2022年盈利能力", local().doc_titles) == "示例科技"


@pytest.mark.parametrize("query", [
    "研究甲企业2022和2023年的存货变化", "分析甲企业2023年营业收入增长原因",
    "分别分析甲企业母公司与合并利润", "比较甲企业2022和2023年现金流",
    "研究示例科技2022年盈利能力",
])
def test_route(query):
    assert rules(RouterInput(query)).route == "deep_research"


def test_specific_risk():
    text = "开展全面风险管理工作。主要面临供应链风险。"
    ref = SimpleNamespace(spans=[SimpleNamespace(text=text)])
    assert "供应链" in excerpt("风险因素", [ref], "经营风险")


def test_response_action():
    text = "公司面临市场需求变化的风险。公司已优化产品结构以应对波动。"
    ref = SimpleNamespace(spans=[SimpleNamespace(text=text)])
    assert excerpt("应对措施", [ref], "风险和应对措施") == "公司已优化产品结构以应对波动。"


def test_wrong_unit_does_not_claim_yuan():
    data = local()
    for key, item in data.by_id.items():
        chunk = replace(item.chunk, text=item.chunk.text.replace("单位：元", "单位：万元"))
        data.by_id[key] = IndexedChunk(chunk, item.doc_title, chunk.text)
    q = "茅台2022年母公司营业收入是多少元？"
    r, _ = exact(q, route(q), None, data)
    assert r.status == "insufficient" and not r.citations and "111元" not in r.answer


def test_report_selection():
    fact = Item("F1", "T1", "甲", "2022", "合并", "营业收入", "111", "元", ("G1",))
    pack = Package("收入", {"T1": "收入"}, {"F1": fact}, [],
                   {"G1": dict(doc_title="年度报告", spans=[dict(page=2)], section="利润表")})
    client = Mock()
    def reply(*args, stats, **kwargs):
        stats.update(prompt_tokens=20, completion_tokens=10)
        return ('{"summary":[99],"sections":{}}' if client.generate_text.call_count == 1
                else '{"summary":[1],"sections":{"T1":[1]}}')
    client.generate_text.side_effect = reply
    d, stats = generate(pack, lambda: client, dict(calls=0, tokens=0),
                        dict(calls=2, tokens=50000), monotonic()+4)
    assert stats["calls"] == 2 and "111元" in finish(pack, d, stats)["markdown"]
