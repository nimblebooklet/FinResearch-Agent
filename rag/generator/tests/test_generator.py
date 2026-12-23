import io
import json
from dataclasses import replace
from unittest.mock import Mock

import pytest

from llm.client import ChatClient
from rag.generator import EvidenceGenerator, GenerationError, InvalidResponse, Status


def test_real_client_with_stubbed_transport(monkeypatch, context, reply):
    def respond(request, timeout):
        payload = json.loads(request.data)
        assert payload["temperature"] == 0.1 and payload["max_tokens"] == 3072
        assert json.loads(payload["messages"][1]["content"])["query"] == context.query
        data = {"choices": [{"message": {"content": reply}}]}
        return io.BytesIO(json.dumps(data).encode())

    monkeypatch.setattr("llm.client.urllib.request.urlopen", respond)
    client = ChatClient("https://example.invalid/v1", "test", "mock", max_retries=1)
    result = EvidenceGenerator(client).generate_fact(context.query, context)
    assert result.status == Status.ANSWERED
    assert result.answer == "合并存货为125.34万元。 [E3]"
    assert result.citations[0] is context.evidences[1]
    assert len({s.chunk_id for s in result.citations[0].spans}) == 2


@pytest.mark.parametrize("bad", ["bad-json", "{}", "unknown-id"])
def test_format_retry_once(context, reply, bad):
    if bad == "unknown-id":
        bad = reply.replace("E3", "E2")
    client = Mock()
    client.chat.side_effect = [bad, reply]
    result = EvidenceGenerator(client).generate_fact(context.query, context)
    assert result.citations == (context.evidences[1],)
    first, second = client.chat.call_args_list
    assert first.args[0][1] == second.args[0][1]
    assert "需要修正" in second.args[0][0]["content"]
    assert "bad-json" not in str(second)


def test_persistent_invalid_response(context, reply):
    client = Mock()
    client.chat.return_value = reply.replace("E3", "E2")
    with pytest.raises(GenerationError, match="引用编号") as error:
        EvidenceGenerator(client).generate_fact(context.query, context)
    assert isinstance(error.value.__cause__, InvalidResponse)
    assert client.chat.call_count == 2


def test_transport_failure_is_not_a_refusal_or_a_format_error(context):
    client = Mock()
    client.chat.side_effect = TimeoutError()
    with pytest.raises(GenerationError, match="调用失败") as error:
        EvidenceGenerator(client).generate_analysis(context.query, context)
    assert isinstance(error.value.__cause__, TimeoutError)
    client.chat.assert_called_once()


def test_invalid_api_envelope(monkeypatch, context):
    transport = Mock(return_value=io.BytesIO(b'{"choices":[{"message":{"content":null}}]}'))
    monkeypatch.setattr("llm.client.urllib.request.urlopen", transport)
    client = ChatClient("https://example.invalid/v1", "test", "mock", max_retries=1)
    with pytest.raises(GenerationError, match="调用失败"):
        EvidenceGenerator(client).generate_fact(context.query, context)
    transport.assert_called_once()


@pytest.mark.parametrize("exhausted", [True, False])
def test_empty_context_does_not_call_model(context, exhausted):
    client = Mock()
    empty = replace(context, evidences=(), context_text="", budget_exhausted=exhausted)
    result = EvidenceGenerator(client).extract_operands("提取存货", empty)
    assert result.status == Status.INSUFFICIENT
    assert not result.citations and not result.operands
    assert ("预算" in result.answer) == exhausted
    client.chat.assert_not_called()


def test_invalid_inputs(context):
    client = Mock()
    with pytest.raises(ValueError):
        EvidenceGenerator(client, max_tokens=0)
    with pytest.raises(ValueError):
        EvidenceGenerator(client).generate_fact(" ", context)
    client.chat.assert_not_called()
