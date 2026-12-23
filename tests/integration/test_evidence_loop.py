"""不同企业/年份的留出场景。固定检索和 LLM，真实规划编译、调度、引用与计算。"""
import json
from unittest.mock import Mock

import pytest

from agent.executor.budget import Limits
from agent.executor.executor import execute_plan
from agent.executor.worker import merge_context
from agent.planner.domain import Context
from agent.planner.schema import Draft
from agent.planner.validator import compile_plan
from config.settings import Settings
from rag.result import RAGTrace
from rag.retriever import IndexedChunk
from rag.schema import Chunk, make_chunk_id


@pytest.mark.parametrize("query,second,expected", [
    ("查询星桥公司2025年合并毛利率", "营业成本", "35.00%"),
    ("只查星桥公司2025年合并毛利率的原文披露值", "营业成本", None),
    ("查询星桥公司2025年合并毛利率", "营业总成本", None),
])
def test_held_out_ratio(query, second, expected):
    doc = "星桥公司2025年年度报告"
    ctx = Context(query, {"d": doc}, ["星桥公司"], ["2025"], ["合并"], [])
    draft = Draft.model_validate({
        "research_goal": query, "companies": ["星桥公司"], "tasks": [{
            "task_id": "T1", "title": "合并毛利率", "dimension": "盈利能力",
            "objective": "查询年度盈利", "metrics": ["毛利率"]}]})
    plan = compile_plan(ctx, draft, ["星桥公司"], [])
    text = ("合并利润表\n单位：万元\n| 项目 | 2025年度 | 2024年度 |\n"
            f"| 营业收入 | 200 | 170 |\n| {second} | 130 | 100 |")
    c = Chunk(make_chunk_id("d", 0, text), "d", text, 0, len(text), 12, "财务报表", kind="table")
    pipe = Mock(k=5)
    pipe.searcher.retriever.settings = Settings()
    pipe.searcher.retriever.by_id = {c.chunk_id: IndexedChunk(c, doc, text)}
    pipe.retrieve.return_value = merge_context(query, []), RAGTrace()
    pipe.client.chat.return_value = json.dumps({
        "status": "partial", "claims": [{"text": "营业收入200万元", "evidence_ids": ["E1"]}],
        "limitations": ["毛利率无直接披露"]})
    output = execute_plan(plan, pipe, Limits())
    assert output.summary["usage"]["searches"] == 2
    record = output.tasks[0]
    if expected:
        assert record["status"] == "completed"
        assert expected in output.answer
        assert record["evidence"][0]["evidence_ids"] == ["G1", "G2"]
        assert record["results"][1]["calculation"]["formula"] == "(200 − 130) ÷ 200 × 100%"
        assert record["recovery"]["before"][0]["status"] == "missing"
    else:
        assert record["status"] in ("partial", "insufficient")
        assert record["evidence"][0]["status"] != "satisfied"
        assert not any(p["calculation"] for p in record["results"])
