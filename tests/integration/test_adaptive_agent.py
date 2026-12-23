"""自动路由及过渡执行路径，离线验证。"""

import io
import json
from unittest.mock import Mock

import pytest

from agent.router.llm_router import router_client
from agent.router.schema import RouterInput
from agent.supervisor import decide
from config.settings import Settings
from graph.builder import SingleAgent
from graph.deps import Dependencies
from rag.pipeline import PipelineError
from rag.result import RAGTrace


@pytest.mark.parametrize("query,expected", [
    ("什么是资产负债率", "chat"),
    ("贵州茅台年度报告中收入是多少", "fast"),
    ("计算中芯国际2019年营收增幅", "fast"),
    ("生成贵州茅台财务研究报告", "deep_research"),
    ("分析中芯国际的偿债能力和经营风险", "deep_research"),
    ("它去年呢", "clarify"),
])
def test_direct_routes(query, expected):
    factory = Mock()
    d = decide(RouterInput(query), factory)
    assert d.route == expected and d.calls == 0
    factory.assert_not_called()


@pytest.mark.parametrize("bad", [
    TimeoutError(), '{"intent":"fact","route":"deep_research"}',
    '{"intent":"analysis","route":"sudo"}', '{"intent":"chat","tool":"search"}', "not json",
])
def test_bad_router(bad):
    chat = Mock()
    router = Mock()
    router.chat.side_effect = [bad]
    deps = Dependencies(chat, Mock(), router=lambda: router)
    r = SingleAgent(deps).ask("帮我看看这个")
    assert r.status == "clarify" and r.trace["router_llm_calls"] == 1
    assert r.decision.source == "fallback"
    chat.assert_not_called()
    deps.pipeline.assert_not_called()


def test_mode_and_context():
    d = decide(RouterInput("生成贵州茅台2024年现金流分析报告", mode="fast"), Mock())
    assert d.source == "manual" and d.route == "fast"
    assert d.periods == ("2024年",) and d.companies == ("贵州茅台",)
    with pytest.raises(ValueError):
        SingleAgent(Dependencies(Mock(), Mock())).ask("你好", mode="deep", react=True)


@pytest.mark.parametrize("mode,query,expected", [
    ("deep", "茅台营收是多少", "react"),
    ("auto", "生成贵州茅台财务分析报告", "react"),
    ("fast", "综合分析茅台的现金流", "rag"),
])
def test_graph_mode(mode, query, expected):
    planner, pipeline = Mock(), Mock()
    pipeline.run.side_effect = PipelineError("retrieve", RAGTrace())
    planner.chat_tools.return_value = {"content": "DONE"}
    deps = Dependencies(lambda: planner, lambda: pipeline)
    result = SingleAgent(deps).ask(query, mode=mode)
    assert result.trace["execution_backend"] == expected
    assert ("尚未生成完整研究报告" in result.answer) == (expected == "react")
    assert result.status == "error" and not result.verified


def test_model_route_and_protocol(monkeypatch):
    content = json.dumps({"intent": "analysis", "route": "deep_research",
                          "companies": ["中芯国际", "杜撰公司"]})
    data = {"choices": [{"message": {"content": content}}], "usage": {"total_tokens": 92}}
    post = Mock(return_value=io.BytesIO(json.dumps(data).encode()))
    monkeypatch.setattr("llm.client.urllib.request.urlopen", post)
    deps = Dependencies.from_settings(Settings(api_key="fake", router_model="routing"))
    d = decide(RouterInput("中芯国际的增长质量怎么样"), deps.router)
    assert d.route == "deep_research" and d.companies == ("中芯国际",)
    assert d.calls == 1 and d.tokens == 92
    body = json.loads(post.call_args.args[0].data)
    assert body["model"] == "routing" and body["max_tokens"] == 512
    assert body["temperature"] == 0 and post.call_args.kwargs["timeout"] == 10
    assert deps.router().max_retries == 1


def test_separate_endpoint_requires_separate_key():
    with pytest.raises(ValueError):
        router_client(Settings(api_key="fake", router_base_url="https://other.invalid"))


def test_growth_quality_is_not_arithmetic():
    model = Mock()
    model.chat.return_value = '{"intent":"analysis","route":"deep_research"}'
    d = decide(RouterInput("茅台的增长质量怎么样"), lambda: model)
    assert d.intent == "analysis" and d.calls == 1
