"""走真实 LangGraph 状态图，替换外部服务，使用内存财报。"""

import json
from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

import main
from graph.builder import SingleAgent
from graph.deps import Dependencies
from rag.compressor import ExtractiveCompressor
from rag.generator import Claim, GeneratedAnswer, Status
from rag.pipeline import PipelineError
from rag.result import RAGResult, RAGTrace
from rag.retriever import IndexedChunk
from rag.router import Task
from rag.schema import Chunk, Hit, make_chunk_id

QUERY = "甲公司2024年营业收入是多少？"


@pytest.fixture
def services():
    text = "2024年营业收入为120万元。"
    chunk = Chunk(make_chunk_id("a", 10, text), "a", text, 10, 10 + len(text), 3)
    doc = IndexedChunk(chunk, "甲公司", text)
    context = ExtractiveCompressor([doc]).compress(QUERY, [Hit(chunk, .9, "rerank")])
    answer = GeneratedAnswer(
        Status.ANSWERED, claims=(Claim(text, ("E1",)),), citations=context.evidences,
    )
    trace = RAGTrace(doc_id="a", chat_calls=1)
    result = RAGResult(QUERY, Task.FACT, answer, trace)
    pipe = SimpleNamespace(
        run=Mock(return_value=(result, context)),
        searcher=SimpleNamespace(retriever=SimpleNamespace(by_id={chunk.chunk_id: doc})),
    )
    return Dependencies(chat=Mock(return_value=Mock()), pipeline=Mock(return_value=pipe))


@pytest.mark.parametrize("query,intent", [
    ("你好！", "chat"), ("你能做什么？", "chat"), ("你好，你能做什么？", "chat"),
    ("它比去年增长多少？", "clarify"),
])
def test_local_paths_do_not_require_keys_or_index(services, query, intent):
    result = SingleAgent(services).ask(query)
    assert result.decision.intent == intent and result.verified
    assert result.trace["path"] == ["supervisor", "chat", "verify"]
    assert result.trace["chat_calls"] == 0
    services.chat.assert_not_called()
    services.pipeline.assert_not_called()


def test_model_classification_and_general_chat(services):
    client = services.chat.return_value
    client.chat.side_effect = ['{"intent":"chat"}', "这是通用概念说明。"]
    result = SingleAgent(services).ask("如何区分权责发生制和收付实现制？")
    assert result.answer == "这是通用概念说明。"
    assert result.trace["chat_calls"] == 2 and result.decision.source == "model"
    services.pipeline.assert_not_called()


@pytest.mark.parametrize("reply", ["   ", RuntimeError("private error")])
def test_invalid_chat_response(services, reply):
    services.chat.return_value.chat.side_effect = [reply]
    result = SingleAgent(services).ask("什么是毛利率？")
    assert result.status == "error" and not result.verified
    assert "private" not in result.answer and result.trace["chat_calls"] == 1
    services.pipeline.assert_not_called()


@pytest.mark.parametrize("reply", [
    "bad json", '{"intent":"export"}', '{"intent":"fact","doc_id":"b"}',
])
def test_invalid_decision_cannot_trigger_tools(services, reply):
    services.chat.return_value.chat.return_value = reply
    result = SingleAgent(services).ask("帮我看看这个")
    assert result.status == "clarify" and result.decision.source == "fallback"
    assert result.trace["chat_calls"] == 1
    services.pipeline.assert_not_called()


def test_reuse_graph_does_not_leak_evidence(services):
    agent = SingleAgent(services)
    result = agent.ask(QUERY)
    assert result.trace["path"] == ["supervisor", "rag", "verify"]
    assert result.verified and result.trace["chat_calls"] == 1
    assert result.to_dict()["citations"][0]["spans"][0]["page"] == 3
    assert "120万元" in result.answer
    following = agent.ask("你好")
    assert not following.citations and following.trace["rag"] is None
    assert len(following.steps) == 3 and all(s.elapsed_ms >= 0 for s in following.steps)
    services.chat.assert_not_called()


def test_model_can_only_choose_task(services):
    query = "请查一下主要供应商"
    services.chat.return_value.chat.return_value = '{"intent":"fact"}'
    pipe = services.pipeline.return_value
    r, c = pipe.run.return_value
    pipe.run.return_value = replace(r, query=query), replace(c, query=query)
    result = SingleAgent(services).ask(query)
    pipe.run.assert_called_once_with(query, task="fact", doc_id=None)
    assert result.verified and result.decision.source == "model"


def test_explicit_parameters_and_missing_doc(services):
    pipe = services.pipeline.return_value
    pipe.run.side_effect = ValueError("private error")
    result = SingleAgent(services).ask("你好", task="analysis", doc_id="missing")
    assert result.status == "error" and "private" not in result.answer
    pipe.run.assert_called_once_with("你好", task="analysis", doc_id="missing")
    services.chat.assert_not_called()


def test_no_evidence_preserves_insufficient(services):
    pipe = services.pipeline.return_value
    r, c = pipe.run.return_value
    missing = GeneratedAnswer(Status.INSUFFICIENT, limitations=("无可用证据。",))
    pipe.run.return_value = replace(r, generated=missing), replace(c, evidences=())
    result = SingleAgent(services).ask(QUERY)
    assert result.verified and result.status == "insufficient" and not result.citations


@pytest.mark.parametrize("fault", [
    "wrong_page", "offset", "text", "unknown", "wrong_doc", "missing",
])
def test_verify_rejects_bad_sources_and_redacts_result(services, fault):
    pipe = services.pipeline.return_value
    result, context = pipe.run.return_value
    answer = result.generated
    ref, = result.citations
    span, = ref.spans
    if fault in ("wrong_page", "offset", "text"):
        change = {"wrong_page": {"page": 77}, "offset": {"start": 11},
                  "text": {"text": "伪造原文"}}[fault]
        ref = replace(ref, spans=(replace(span, **change),))
        context = replace(context, evidences=(ref,))
        answer = replace(answer, citations=(ref,))
    elif fault == "unknown":
        answer = replace(answer, claims=(Claim("错误", ("E999",)),))
    elif fault == "missing":
        answer = replace(answer, citations=())
    pipe.run.return_value = replace(result, generated=answer), context
    got = SingleAgent(services).ask(QUERY, doc_id="b" if fault == "wrong_doc" else "a")
    assert got.status == "error" and not got.verified and got.rag is None
    assert got.steps[-1].outcome == "error"
    assert not got.citations and "120万元" not in got.answer


def test_failure_is_not_an_unsupported_answer(services):
    trace = RAGTrace(chat_calls=2)
    services.pipeline.return_value.run.side_effect = PipelineError("generate", trace)
    result = SingleAgent(services).ask(QUERY)
    assert result.status == "error" and result.trace["chat_calls"] == 2
    assert result.trace["steps"][-1]["outcome"] == "skipped"


def test_invalid_query_and_task(services):
    agent = SingleAgent(services)
    for query, opts in [("", {}), ("问题", {"task": "export"}), ("问题", {"doc_id": " "})]:
        with pytest.raises(ValueError):
            agent.ask(query, **opts)
    services.chat.assert_not_called()
    services.pipeline.assert_not_called()


def test_agent_cli_json_and_trace(monkeypatch, capsys, services):
    monkeypatch.setattr(SingleAgent, "from_settings", lambda _: SingleAgent(services))
    monkeypatch.setattr(main, "load_settings", lambda: None)
    assert main.main(["agent", QUERY, "--json", "--trace"]) == 0
    output = capsys.readouterr()
    assert json.loads(output.out)["status"] == "answered"
    assert json.loads(output.err)["path"] == ["supervisor", "rag", "verify"]
