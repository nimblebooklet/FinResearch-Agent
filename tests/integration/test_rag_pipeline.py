"""离线集成，真实精排编排、压缩、Prompt、解析和引用绑定，无网络或现成索引依赖。"""

import io
import json
from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

import main
from agent.executor.aggregate import aggregate, validate
from agent.executor.budget import Budget, Limits, StopWork
from agent.executor.evidence_pool import EvidencePool
from agent.executor.schema import TaskResult
from agent.executor.worker import WorkerPipeline, calculation
from config.settings import Settings
from graph.builder import SingleAgent
from graph.deps import Dependencies
from llm.client import ChatClient
from rag.calculator import CannotCalculate, calculate
from rag.compressor import CompressionConfig, ExtractiveCompressor
from rag.eval.e2e_eval import evaluate, summarize
from rag.generator import Status
from rag.generator.eval.dataset import EvalQuestion, ExpectedValue
from rag.pipeline import PipelineError, RAGPipeline
from rag.reranker import RerankedRetriever
from rag.retriever import IndexedChunk
from rag.router import Task, route
from rag.schema import Chunk, Hit, make_chunk_id

QUESTION = "甲公司2024年营业收入较2023年增长率是多少？"
TABLE = (
    "合并利润表\n单位：万元\n| 项目 | 2024年度 | 2023年度 |\n"
    "| --- | --- | --- |\n| 营业收入 | 1,125.00 | 1,000.00 |\n"
    "| 销售费用 | 125.00 | 0.00 |\n| 净利润 | (75.00) | 18.00 |"
)


def operand(year, value, metric="营业收入", **kwargs):
    return {"company": "甲公司", "metric": metric, "value": value, "period": f"{year}年度",
            "unit": "万元", "scope": "合并", "evidence_ids": ["E1"], **kwargs}


def reply(*ops, status="answered", limitations=()):
    data = {"status": status, "limitations": limitations}
    if ops:
        data["operands"] = ops
    else:
        data["claims"] = [{"text": "披露的营业收入为1,125.00万元。", "evidence_ids": ["E1"]}]
    return json.dumps(data, ensure_ascii=False)


def item(doc_id, text):
    cid = make_chunk_id(doc_id, 12, text)
    chunk = Chunk(cid, doc_id, text, 12, 12 + len(text), 5, "财务报表", kind="table")
    return IndexedChunk(chunk, doc_id, text)


@pytest.fixture
def pipe():
    a, b = item("a", TABLE), item("b", TABLE.replace("1,125.00", "2,000.00"))
    # 故意返回越界候选，验证显式文档限定在进入精排前起效。
    retriever = SimpleNamespace(
        settings=Settings(), by_id={i.chunk.chunk_id: i for i in [a, b]},
        doc_titles={"a": "甲", "b": "乙"}, route=Mock(return_value=("a", 0.6)),
        search=Mock(return_value=[Hit(b.chunk, 1, "hybrid"), Hit(a.chunk, .6, "hybrid")]),
    )
    reranker = Mock()
    reranker.rerank.side_effect = lambda q, items, top_k: [
        (i.id, float(n)) for n, i in enumerate(items)
    ]
    return RAGPipeline(
        RerankedRetriever(retriever, reranker), ExtractiveCompressor([a, b]),
        Mock(chat=Mock(return_value=reply())),
    )


@pytest.mark.parametrize("query,task", [
    ("公司营业收入是多少元？", Task.FACT),
    ("年报披露的营业收入同比增幅是多少？", Task.FACT),
    ("营业利润同比增长的原因是什么？", Task.ANALYSIS),
    ("可能有哪些信用风险？", Task.ANALYSIS),
    ("上年和今年销售费用相差多少？", Task.CALCULATION),
    ("2018至2019年资产变化幅度是多少？", Task.CALCULATION),
    ("收入中设备销售占多少？", Task.CALCULATION),
])
def test_routes(query, task):
    assert route(query) == task


def test_fact_doc_filter_and_spans(pipe):
    result = pipe.ask("甲公司2024年营业收入是多少？", doc_id="a")
    r = pipe.searcher.retriever
    r.route.assert_not_called()
    assert result.status == Status.ANSWERED and result.trace.chat_calls == 1
    assert len(pipe.searcher.reranker.rerank.call_args.args[1]) == 1
    assert result.trace.ranked_ids == result.trace.candidate_ids == [result.citations[0].chunk_id]
    assert result.citations[0].doc_id == "a"
    assert "[E1]" in result.answer
    for span in result.citations[0].spans:
        assert span.text == TABLE[span.start - 12:span.end - 12]
    assert json.loads(json.dumps(result.to_dict()))["citations"][0]["page"] == 5


def test_analysis_override_and_multiple_docs(pipe):
    result = pipe.ask("甲公司与乙公司收入对比", task="analysis")
    pipe.searcher.retriever.route.assert_not_called()
    assert result.task == "analysis" and len(result.trace.candidate_ids) == 2
    assert "披露" in pipe.client.chat.call_args.args[0][0]["content"]


def test_invalid_requests_do_not_retrieve(pipe):
    for query, options in [("", {}), ("问题", {"doc_id": "missing"}), ("问题", {"task": "x"})]:
        with pytest.raises(ValueError):
            pipe.ask(query, **options)
    pipe.searcher.retriever.search.assert_not_called()


@pytest.mark.parametrize("empty", [True, False])
def test_no_context_no_model(pipe, empty):
    if empty:
        pipe.searcher.retriever.search.return_value = []
    else:
        pipe.compressor = ExtractiveCompressor([], config=CompressionConfig(max_tokens=0))
    result = pipe.ask("公司营业收入是多少？")
    assert result.status == "insufficient" and not result.citations
    pipe.client.chat.assert_not_called()


def test_fallback_and_format_repair(pipe):
    pipe.searcher.reranker.rerank.side_effect = TimeoutError()
    pipe.client.chat.side_effect = ["", reply()]
    result = pipe.ask("营业收入是多少？")
    assert result.trace.rerank_fallback and result.trace.chat_calls == 2
    assert [c.kwargs["max_tokens"] for c in pipe.client.chat.call_args_list] == [3072, 4096]


def test_service_error_not_refusal(pipe):
    pipe.client.chat.side_effect = RuntimeError("sensitive")
    with pytest.raises(PipelineError) as ex:
        pipe.ask("营业收入是多少？")
    assert ex.value.stage == "generate" and "sensitive" not in str(ex.value)
    assert ex.value.trace.chat_calls == 1


def test_growth_and_period_order(pipe):
    pipe.client.chat.return_value = reply(operand(2023, "1,000.00"), operand(2024, "1,125.00"))
    result = pipe.ask(QUESTION)
    assert result.status == "answered"
    assert result.calculation.value == "12.50"
    assert "12.50%" in result.answer and "1125.00 − 1000.00" in result.answer
    assert result.calculation.evidence_ids == ("E1",)
    for query, expected in [
        ("2024年比2023年增加了多少万元？", "125.00"),
        ("2023年和2024年收入相差多少？", "125.00"),
        ("2023年营业收入减去2024年营业收入", "-125.00"),
    ]:
        assert calculate(query, result.generated).value == expected


def test_share_and_zero_base(pipe):
    pipe.client.chat.return_value = reply(
        operand(2024, "1,125.00"), operand(2024, "125.00", "销售费用")
    )
    result = pipe.ask("甲公司2024年销售费用占营业收入的比例是多少？")
    assert result.calculation.value == "11.11" and result.calculation.unit == "%"
    assert calculate("营业收入中销售费用占多少？", result.generated).value == "11.11"
    pipe.client.chat.return_value = reply(
        operand(2024, "125.00", "销售费用"), operand(2023, "0.00", "销售费用")
    )
    blocked = pipe.ask("甲公司2024年销售费用同比增长多少？")
    assert blocked.status == "partial" and "零" in blocked.answer


@pytest.mark.parametrize("changes", [
    {"company": "另一公司"}, {"period": "2024年度"}, {"scope": "母公司"},
    {"unit": "元"}, {"value": "123.45"}, {"value": "1,000.00%"},
    {"metric": "营业总收入"}, {"period": "2023年一季度"},
])
def test_invalid_pair_does_not_calculate(pipe, changes):
    pipe.client.chat.return_value = reply(
        operand(2024, "1,125.00"), {**operand(2023, "1,000.00"), **changes}
    )
    result = pipe.ask(QUESTION)
    assert result.status == "partial" and result.calculation is None
    assert result.calculation_error and result.citations


def test_negative_and_unverified_units(pipe):
    pipe.client.chat.return_value = reply(
        operand(2023, "18.00", "净利润"), operand(2024, "(75.00)", "净利润")
    )
    result = pipe.ask("甲公司2024年净利润较2023年增减额为多少？")
    assert result.calculation.value == "-93.00"
    ops = result.generated.operands
    for bad in [
        (replace(ops[0], period="2024年"), replace(ops[1], period="2023年")),
        tuple(replace(o, unit="元") for o in ops),
    ]:
        with pytest.raises(CannotCalculate):
            calculate("2024年净利润同比增长多少？", replace(result.generated, operands=bad))


@pytest.mark.parametrize("status", ["ambiguous", "partial", "conflict"])
def test_nonfinal_answer_preserved(pipe, status):
    pipe.client.chat.return_value = reply(
        operand(2024, "1,125.00"), operand(2023, "1,000.00"),
        status=status, limitations=["请确认口径。"],
    )
    result = pipe.ask(QUESTION)
    assert result.status == status and result.calculation is None
    assert "请确认口径" in result.answer and result.citations


@pytest.fixture
def dual_scope(pipe):
    """模拟同一份报告中的两张正式利润表，故意打乱操作数顺序。"""
    consolidated = item("a", TABLE)
    text = TABLE.replace("合并", "母公司").replace("1,125.00", "850.00")
    start = consolidated.chunk.end + 1
    parent = IndexedChunk(
        Chunk(make_chunk_id("a", start, text), "a", text, start, start + len(text),
              6, "财务报表", kind="table"),
        "a", text,
    )
    docs = [parent, consolidated]
    pipe.searcher.retriever.by_id = {i.chunk.chunk_id: i for i in docs}
    pipe.searcher.retriever.search.return_value = [Hit(i.chunk, 1, "hybrid") for i in docs]
    pipe.compressor = ExtractiveCompressor(docs)
    ops = [
        operand(2023, "1,000.00", scope="母公司", evidence_ids=["E2"]),
        operand(2024, "1,125.00"),
        operand(2024, "850.00", scope="母公司", evidence_ids=["E2"]),
        operand(2023, "1,000.00"),
    ]
    return pipe, ops


def test_parallel_calculations_cannot_pass_as_single_rate(dual_scope):
    pipe, ops = dual_scope
    pipe.client.chat.return_value = reply(*ops, status="ambiguous", limitations=["请确认口径。"])
    result = pipe.ask(QUESTION)
    assert result.status == result.generated.status == "ambiguous"
    assert result.calculation is None and result.trace.chat_calls == 1
    assert [(c.scope, c.value, c.evidence_ids) for c in result.scoped_calculations] == [
        ("合并", "12.50", ("E1",)), ("母公司", "-15.00", ("E2",)),
    ]
    assert len(result.to_dict()["scoped_calculations"]) == 2
    assert "请确认口径" in result.answer and "-15.00%" in result.answer


@pytest.mark.parametrize("change", [
    {"scope": ""}, {"unit": "元"}, {"period": "2022年"}, {"value": "111.11"},
    {"company": "乙公司"}, {"metric": "净利润"}, {"evidence_ids": ["E1"]},
])
def test_unverified_scope_pair_does_not_produce_rate(dual_scope, change):
    pipe, ops = dual_scope
    ops[2].update(change)
    pipe.client.chat.return_value = reply(*ops, status="ambiguous", limitations=["待确认"])
    result = pipe.ask(QUESTION)
    assert result.status == "ambiguous"
    assert not result.scoped_calculations and result.calculation is None


def test_scoped_growth_rejects_values_from_reversed_year_columns(dual_scope):
    pipe, ops = dual_scope
    ops[0]["value"], ops[2]["value"] = ops[2]["value"], ops[0]["value"]
    pipe.client.chat.return_value = reply(*ops, status="ambiguous", limitations=["待确认"])
    assert not pipe.ask(QUESTION).scoped_calculations


def test_cli_json(monkeypatch, pipe, capsys):
    monkeypatch.setattr(main.RAGPipeline, "from_settings", lambda settings: pipe)
    monkeypatch.setattr(main, "load_settings", Settings)
    assert main.main(["ask", "营业收入是多少？", "--json"]) == 0
    assert json.loads(capsys.readouterr().out)["status"] == "answered"
    assert main.main(["ask", "营业收入是多少？", "--doc-id", "x", "--json"]) == 1
    assert json.loads(capsys.readouterr().out)["status"] == "error"


def test_e2e_blind_query_and_reference_score(pipe):
    cid = next(iter(pipe.searcher.retriever.by_id))
    q = EvalQuestion(
        id="test", category="growth", query=QUESTION, task="extract_operands",
        doc="甲.pdf", expected_status="answered", company="甲公司", metric="营业收入",
        period="2024年", standard_chunk_ids=(cid,),
        expected_values=tuple(ExpectedValue(
            value=v, source_chunk_id=cid, company="甲公司", metric="营业收入",
            period=f"{year}年", unit="万元", scope="合并",
        ) for year, v in [(2024, "1,125.00"), (2023, "1,000.00")]),
    )
    pipe.client.chat.return_value = reply(operand(2023, "1,000.00"), operand(2024, "1,125.00"))
    row = evaluate(pipe, q, {cid: pipe.searcher.retriever.by_id[cid].chunk})
    assert row["strict_success"] and row["issue"] == "ok"
    assert json.loads(pipe.client.chat.call_args.args[0][1]["content"])["query"] == QUESTION
    assert summarize([row])["growth"]["rate"] == 1
    pipe.client.chat.side_effect = TimeoutError()
    failed = evaluate(pipe, q, {cid: pipe.searcher.retriever.by_id[cid].chunk})
    assert failed["issue"] == "error_generate" and not failed["strict_success"]
    assert all(failed[k] for k in ("task_ok", "recall", "ranked", "retained"))


def tool_call(number, name, **args):
    return {"tool_calls": [{
        "id": str(number), "type": "function",
        "function": {"name": name, "arguments": json.dumps(args)},
    }]}


def run_tools(pipe, *replies, query="甲公司2024年营业收入是多少？", memory=None):
    client = pipe.client
    client.chat_tools.side_effect = replies
    agent = SingleAgent(Dependencies(lambda: client, lambda: pipe, memory))
    return agent.ask(query, doc_id="a", react=True)


def test_react_calculation(pipe):
    pipe.client.chat.return_value = reply(operand(2023, "1,000.00"), operand(2024, "1,125.00"))
    got = run_tools(pipe, tool_call(1, "search_documents"),
                    tool_call(2, "calculate_financial"), query=QUESTION)
    assert got.verified and got.rag.calculation.value == "12.50"
    assert got.trace["chat_calls"] == 3
    assert got.trace["path"] == ["supervisor", "plan", "tools", "plan", "tools", "verify"]
    assert pipe.searcher.retriever.search.call_count == 1


def test_executor_react_operands_and_global_refs(pipe):
    meter = Budget(Limits()).meter()
    pipe.client.chat.return_value = reply(operand(2023, "1,000.00"), operand(2024, "1,125.00"))
    pipe.client.chat_tools.side_effect = [
        tool_call(1, "search_documents"), tool_call(2, "calculate_financial")]
    answer = calculation(WorkerPipeline(pipe, EvidencePool(), meter, {}), QUESTION, "a")
    assert answer.calculation.value == "12.50"
    assert (meter.usage.calls, meter.usage.tools, meter.usage.searches) == (3, 2, 1)
    task = SimpleNamespace(task_id="T1", title="增长率", depends_on=[], evidence_ids=[])
    plan = SimpleNamespace(tasks=[task], document_ids={"甲": ["a"]}, plan_id="x", limitations=[])
    result = aggregate(plan, [TaskResult("T1", "completed", parts=[answer])], {})
    assert validate(result, plan) and "[G1]" in result.answer
    part = result.tasks[0]["results"][0]
    assert part["calculation"]["evidence_ids"] == ("G1",)
    assert all(o["evidence_ids"] == ("G1",) for o in part["operands"])


def test_worker_budget_includes_generator_retry(pipe):
    meter = Budget(Limits(calls=2)).meter()
    pipe.client.chat_tools.return_value = {"content": "DONE"}
    pipe.client.chat.return_value = ""
    with pytest.raises(StopWork):
        calculation(WorkerPipeline(pipe, EvidencePool(), meter, {}), QUESTION, "a")
    assert meter.usage.calls == 2 and pipe.client.chat.call_count == 1


def test_react_observations_and_no_unverified_output(pipe):
    got = run_tools(pipe, tool_call(1, "search_documents"),
                    tool_call(2, "get_evidence", evidence_id="E1"), {"content": "错误答案"})
    assert got.verified and "错误答案" not in got.answer and got.stop == "finish"
    messages, tools = pipe.client.chat_tools.call_args.args
    assert [m["tool_call_id"] for m in messages if m["role"] == "tool"] == ["1", "2"]
    assert "1,125.00" in messages[-1]["content"] and "2,000.00" not in str(messages)
    assert "search_memory" not in str(tools)
    assert pipe.searcher.retriever.search.call_count == 1


@pytest.mark.parametrize("bad", [
    tool_call(1, "unknown"), tool_call(1, "search_memory"),
    tool_call(1, "search_documents", doc_id="b"), tool_call(1, "calculate_financial"),
    {"tool_calls": [{}]}, {"tool_calls": [1, 2]},
])
def test_react_invalid_calls_use_original_scoped_pipeline(pipe, bad):
    got = run_tools(pipe, bad)
    assert got.verified and got.stop == "invalid_call"
    assert got.citations[0].doc_id == "a" and "tools" not in got.trace["path"]


def test_react_repeat(pipe):
    got = run_tools(pipe, tool_call(1, "search_documents"), tool_call(2, "search_documents"))
    assert got.stop == "repeat" and pipe.searcher.retriever.search.call_count == 1


def test_react_budget_and_memory_isolation(pipe):
    memory = Mock()
    memory.recall.return_value = "用户偏好：虚构数值9999"
    got = run_tools(pipe, tool_call(1, "search_memory"), tool_call(2, "list_documents"),
                    tool_call(3, "search_documents"), tool_call(4, "search_documents", hint="收入"),
                    memory=memory)
    assert got.verified and got.stop == "budget" and got.trace["chat_calls"] == 5
    assert pipe.searcher.retriever.search.call_count == 2
    assert "9999" not in str(pipe.client.chat.call_args) and "9999" not in str(got.to_dict())
    memory.remember.assert_not_called()


def test_react_catalog_scope(pipe):
    got = run_tools(pipe, tool_call(1, "list_documents"), query="列出可用文档")
    assert got.verified and got.answer == "a 甲"
    pipe.searcher.retriever.search.assert_not_called()


def test_react_planner_failure(pipe):
    got = run_tools(pipe, TimeoutError())
    assert got.verified and got.stop == "planner_error" and got.trace["chat_calls"] == 2


def test_catalog_fallback_never_generates(pipe):
    got = run_tools(pipe, TimeoutError(), query="列出可用文档")
    assert got.verified and got.answer == "a 甲" and got.stop == "planner_error"
    pipe.client.chat.assert_not_called()


def completion(content, reason="stop", reasoning=None):
    msg = {"content": content, "reasoning_content": "private"}
    usage = {"prompt_tokens": 500, "completion_tokens": reasoning or 100}
    if reasoning:
        usage["completion_tokens_details"] = {"reasoning_tokens": reasoning}
    body = {"choices": [{"message": msg, "finish_reason": reason}], "usage": usage}
    return io.BytesIO(json.dumps(body).encode())


@pytest.mark.parametrize("first", ["", None, '{"status":"ans'])
def test_retry_after_length(pipe, monkeypatch, first):
    transport = Mock(side_effect=[completion(first, "length", 3072), completion(reply())])
    monkeypatch.setattr("llm.client.urllib.request.urlopen", transport)
    pipe.client = ChatClient("https://api.deepseek.com/v1", "fake", "deepseek-flash")
    result = pipe.ask("分析甲公司营业收入")
    attempts = result.trace.generation_attempts
    assert result.status == Status.ANSWERED and result.trace.chat_calls == 2
    assert [a["max_tokens"] for a in attempts] == [3072, 4096]
    assert attempts[0]["reasoning_tokens"] == 3072 and attempts[1]["reasoning_tokens"] is None
    assert attempts[0]["content_chars"] == len(first or "")
    assert "private" not in str(result.to_dict())
    requests = [json.loads(c.args[0].data) for c in transport.call_args_list]
    assert "thinking" not in requests[0] and requests[1]["thinking"] == {"type": "disabled"}


@pytest.mark.parametrize("host,model,query,disabled", [
    ("api.deepseek.com", "deepseek-flash", "请生成甲公司现金流分析报告", True),
    ("api.deepseek.com", "deepseek-flash", "甲公司年度报告中营业收入是多少", False),
    ("api.deepseek.com", "other", "生成现金流分析报告", False),
    ("example.invalid", "deepseek-flash", "生成现金流分析报告", False),
])
def test_report_generation_policy(pipe, monkeypatch, host, model, query, disabled):
    transport = Mock(return_value=completion(reply()))
    monkeypatch.setattr("llm.client.urllib.request.urlopen", transport)
    pipe.client = ChatClient("https://" + host, "fake", model)
    got = pipe.ask(query)
    assert got.trace.generation_attempts[0]["thinking_disabled"] is disabled
    assert ("thinking" in json.loads(transport.call_args.args[0].data)) is disabled


def test_failure_retains_diagnostics_and_rejects_unknown_citation(pipe, monkeypatch):
    transport = Mock(side_effect=[completion("", "length", 3072),
                                  completion(reply().replace("E1", "E999"))])
    monkeypatch.setattr("llm.client.urllib.request.urlopen", transport)
    pipe.client = ChatClient("https://api.deepseek.com", "fake", "deepseek-flash")
    with pytest.raises(PipelineError) as exc:
        pipe.ask("分析甲公司营业收入")
    assert len(exc.value.trace.generation_attempts) == transport.call_count == 2
